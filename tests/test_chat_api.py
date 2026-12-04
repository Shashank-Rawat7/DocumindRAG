"""C10.4 tests: POST /api/v1/ask and its ownership-scoped read-back helper.

The real application, the real C9 pipeline and the real database (documind_test). Nothing is
mocked except the three outside collaborators: the embedding model (a fake), the Groq provider
(a scripted fake) and the readiness check (fixed settings), all replaced the way
tests/test_chat_deps.py does it. No Groq, no model download.
"""

import hashlib
from datetime import timedelta
from types import SimpleNamespace

import numpy as np
import pytest
from fastapi.testclient import TestClient
from pydantic import SecretStr
from sqlalchemy import event

from app.api import chat as chat_api
from app.api import chat_deps
from app.api.chat_errors import (
    ERROR_CODE_MAPPING,
    IN_PROGRESS,
    KEY_REUSED,
    NOT_FOUND,
    map_error_code,
)
from app.core import chat_config
from app.core.chat_config import ChatConfigError, ChatSettings
from app.core.database import SessionLocal, engine
from app.core.rate_limit import limiter
from app.crud.conversation import get_message_pair_with_citations
from app.main import app
from app.rag import chat_error_codes as codes
from app.rag.chat_idempotency import canonical_request_sha256
from app.rag.chat_provider import ProviderUsage, completed, rate_limited, unusable
from app.rag.chat_request_registration import RegistrationOutcome, register_request
from tests.chat_fakes import ScriptedProvider
from tests.chat_pipeline_db import (
    add_attempt,
    attempt_history,
    execute,
    expire_lease,
    rows,
    snapshot,
)

SETTINGS = ChatSettings(
    groq_api_key=SecretStr("not-a-real-key"), daily_token_limit=10_000_000, model="m"
)
USAGE = ProviderUsage(prompt_tokens=50, completion_tokens=20)
QUESTION = "What does chunk number 0 say?"
ANSWER = "It says so [1] and also [2]."
KEY = "key-1"
HOUR = timedelta(hours=1)
NO_ANSWER_DETAIL = ERROR_CODE_MAPPING[codes.NO_CONTEXT].detail
CITATION_FIELDS = {
    "ordinal",
    "marker",
    "document_id",
    "chunk_index",
    "start_offset",
    "end_offset",
    "page_start",
    "page_end",
    "span_sha256",
    "source_version",
    "source_sha256",
}
MESSAGE_FIELDS = {
    "id",
    "seq",
    "role",
    "content",
    "created_at",
    "citations",
    "attribution",
}


# ---------------------------------------------------------------- seeding and helpers


def user_id(email="alice@example.com"):
    return execute("SELECT id FROM users WHERE email = :e", e=email).scalar_one()


def vector_literal(index):
    values = [0.0] * 384
    values[0] = 1.0
    values[1] = 0.1 * index  # chunk 0 is nearest to the query, then 1, then 2
    return "[" + ",".join(str(v) for v in values) + "]"


def make_world(owner, chunks=3):
    """An indexed document with a consistent extracted text, so C10.2a can verify spans."""
    texts = [f"chunk number {i}" for i in range(chunks)]
    full = "".join(t.ljust(100) for t in texts)  # chunk i starts at offset i * 100
    document = execute(
        "INSERT INTO documents (filename, owner_id, source_version, source_sha256,"
        " indexing_status, indexed_source_version, indexed_signature,"
        " indexed_embedding_id, indexed_at, extracted_text)"
        " VALUES ('d.txt', :o, 1, :s, 'indexed', 1, 'sig', 'emb', now(), :x)"
        " RETURNING id",
        o=owner,
        s=hashlib.sha256(full.encode()).hexdigest(),
        x=full,
    ).scalar_one()
    for i, text in enumerate(texts):
        execute(
            "INSERT INTO document_chunks (document_id, chunk_index, start_offset,"
            " end_offset, text, span_sha256, embedding)"
            " VALUES (:d, :i, :s, :e, :t, :h, CAST(:v AS vector))",
            d=document,
            i=i,
            s=i * 100,
            e=i * 100 + len(text),
            t=text,
            h=hashlib.sha256(text.encode()).hexdigest(),
            v=vector_literal(i),
        )
    return document


def add_conversation(owner, title=None):
    return execute(
        "INSERT INTO conversations (owner_id, title) VALUES (:o, :t) RETURNING id",
        o=owner,
        t=title,
    ).scalar_one()


def add_message(conversation, seq, role, content):
    return execute(
        "INSERT INTO messages (conversation_id, seq, role, content)"
        " VALUES (:c, :s, :r, :t) RETURNING id",
        c=conversation,
        s=seq,
        r=role,
        t=content,
    ).scalar_one()


def add_citation(message_id, ordinal):
    return execute(
        "INSERT INTO message_citations (message_id, ordinal, marker, document_id,"
        " chunk_index, start_offset, end_offset, span_sha256, source_version,"
        " source_sha256) VALUES (:m, :o, :o, 900, :o, 10, 17, :h, 1, :h) RETURNING id",
        m=message_id,
        o=ordinal,
        h="a" * 64,
    ).scalar_one()


def count(table):
    return rows(f"SELECT count(*) FROM {table}")[0][0]


def register(owner, key=KEY, conversation_id=None, question=QUESTION):
    """Register exactly what POST /ask would, through the real service."""
    with SessionLocal() as db:
        return register_request(
            db,
            owner,
            key,
            canonical_request_sha256("chat.ask", conversation_id, question, {}),
            conversation_id=conversation_id,
        )


def fail_request(request_id, code):
    execute(
        "UPDATE chat_requests SET status = 'failed', error_code = :c,"
        " completed_at = now() WHERE id = :i",
        c=code,
        i=request_id,
    )


class _Provider:
    """What the factory hands out per request: delegates to one shared script."""

    def __init__(self, shared):
        self._shared = shared
        self.closed = 0

    def generate(self, system_message, user_message):
        return self._shared.generate(system_message, user_message)

    def close(self):
        self.closed += 1


class FakeEmbedder:
    embedding_id = "emb"

    def embed_query(self, text):
        vector = np.zeros(384, dtype=np.float32)
        vector[0] = 1.0
        return vector


@pytest.fixture
def wired(monkeypatch):
    shared = ScriptedProvider([])
    created = []

    def factory(settings):
        provider = _Provider(shared)
        created.append(provider)
        return provider

    monkeypatch.setattr(chat_deps, "get_embedder", lambda: FakeEmbedder())
    monkeypatch.setattr(chat_deps, "create_chat_provider", factory)
    monkeypatch.setattr(chat_deps, "get_ready_chat_settings", lambda: SETTINGS)
    return SimpleNamespace(provider=shared, created=created)


@pytest.fixture
def api():
    return TestClient(app, raise_server_exceptions=False)


@pytest.fixture
def alice(auth_headers):
    return user_id()


def ask(client, headers, key=KEY, **body):
    body = {"question": QUESTION, **body}
    return client.post(
        "/api/v1/ask", json=body, headers={**headers, "Idempotency-Key": key}
    )


def answered(wired, client, headers, script=None, **body):
    wired.provider._script.extend(script or [completed(ANSWER, USAGE)])
    response = ask(client, headers, **body)
    assert response.status_code == 200, response.text
    return response


# ---------------------------------------------------------------- the read-back helper


def seed_pair(owner):
    conversation = add_conversation(owner)
    user = add_message(conversation, 1, "user", "What is X?")
    assistant = add_message(conversation, 2, "assistant", "X is Y [1] and Z [2].")
    add_citation(assistant, 2)
    add_citation(assistant, 1)
    return conversation, user, assistant


def pair(conversation, user, assistant, owner):
    with SessionLocal() as db:
        found = get_message_pair_with_citations(
            db, conversation, user, assistant, owner_id=owner
        )
        if found is None:
            return None
        (u, u_cites), (a, a_cites) = found
        return (
            (u.id, u.role, [c.ordinal for c in u_cites]),
            (a.id, a.role, [c.ordinal for c in a_cites]),
        )


def test_the_helper_returns_both_messages_with_their_citations_in_ordinal_order(
    alice,
):
    conversation, user, assistant = seed_pair(alice)
    assert pair(conversation, user, assistant, alice) == (
        (user, "user", []),
        (assistant, "assistant", [1, 2]),
    )


def test_the_helper_is_scoped_to_the_owner(alice, make_user):
    make_user("bob@example.com")
    conversation, user, assistant = seed_pair(alice)
    assert pair(conversation, user, assistant, user_id("bob@example.com")) is None


def test_the_helper_needs_both_messages_in_that_conversation(alice):
    conversation, user, assistant = seed_pair(alice)
    other = add_conversation(alice)
    foreign = add_message(other, 1, "assistant", "elsewhere")
    assert pair(other, user, assistant, alice) is None
    assert pair(conversation, user, foreign, alice) is None
    assert pair(conversation, user, 999999, alice) is None


def test_the_helper_refuses_swapped_roles_and_identical_ids(alice):
    conversation, user, assistant = seed_pair(alice)
    assert pair(conversation, assistant, user, alice) is None
    assert pair(conversation, user, user, alice) is None


@pytest.mark.parametrize("bad", [0, -1, 2**31, 2**63])
def test_the_helper_answers_impossible_ids_without_touching_the_database(alice, bad):
    conversation, user, assistant = seed_pair(alice)
    assert pair(bad, user, assistant, alice) is None
    assert pair(conversation, bad, assistant, alice) is None
    assert pair(conversation, user, bad, alice) is None


def test_the_helper_reads_nothing_once_the_conversation_is_deleted(alice):
    conversation, user, assistant = seed_pair(alice)
    execute("DELETE FROM conversations WHERE id = :i", i=conversation)
    assert pair(conversation, user, assistant, alice) is None


def test_the_helper_is_two_queries(alice):
    conversation, user, assistant = seed_pair(alice)
    statements = []

    def record(conn, cursor, statement, *rest):
        statements.append(statement)

    event.listen(engine, "before_cursor_execute", record)
    try:
        assert pair(conversation, user, assistant, alice) is not None
    finally:
        event.remove(engine, "before_cursor_execute", record)
    assert len(statements) == 2


# ---------------------------------------------------------------- a new answer


def test_a_new_question_is_answered_with_both_persisted_messages(
    api, wired, auth_headers, alice
):
    make_world(alice)
    response = answered(wired, api, auth_headers)
    body = response.json()

    assert set(body) == {
        "status",
        "replayed",
        "conversation_id",
        "user_message",
        "assistant_message",
    }
    assert (body["status"], body["replayed"]) == ("answered", False)
    user, assistant = body["user_message"], body["assistant_message"]
    assert set(user) == set(assistant) == MESSAGE_FIELDS
    assert (user["seq"], user["role"], user["content"]) == (1, "user", QUESTION)
    assert user["citations"] == []
    assert user["attribution"] is None and assistant["attribution"] is None  # no tags
    assert (assistant["seq"], assistant["role"]) == (2, "assistant")
    assert assistant["content"] == ANSWER
    assert [c["ordinal"] for c in assistant["citations"]] == [1, 2]
    assert all(set(c) == CITATION_FIELDS for c in assistant["citations"])

    stored = rows(
        "SELECT id, conversation_id, role, content FROM messages ORDER BY seq"
    )
    assert [(r[0], r[2], r[3]) for r in stored] == [
        (user["id"], "user", QUESTION),
        (assistant["id"], "assistant", ANSWER),
    ]
    assert {r[1] for r in stored} == {body["conversation_id"]}
    assert len(wired.provider.calls) == 1


def test_the_response_citations_are_the_stored_rows(api, wired, auth_headers, alice):
    make_world(alice)
    body = answered(wired, api, auth_headers).json()
    stored = rows(
        "SELECT ordinal, marker, document_id, chunk_index, start_offset, end_offset,"
        " page_start, page_end, span_sha256, source_version, source_sha256"
        " FROM message_citations WHERE message_id = :m ORDER BY ordinal",
        m=body["assistant_message"]["id"],
    )
    sent = [
        tuple(c[name] for name in sorted(CITATION_FIELDS, key=_COLUMN_ORDER.index))
        for c in body["assistant_message"]["citations"]
    ]
    assert sent == [tuple(r) for r in stored]
    assert len(stored) == 2


_COLUMN_ORDER = [
    "ordinal",
    "marker",
    "document_id",
    "chunk_index",
    "start_offset",
    "end_offset",
    "page_start",
    "page_end",
    "span_sha256",
    "source_version",
    "source_sha256",
]


def test_the_citations_work_with_the_c10_2a_span_endpoint(
    api, wired, auth_headers, alice
):
    make_world(alice)
    body = answered(wired, api, auth_headers).json()
    conversation = body["conversation_id"]
    message = body["assistant_message"]["id"]
    texts = {}
    for citation in body["assistant_message"]["citations"]:
        span = api.get(
            f"/api/v1/conversations/{conversation}/messages/{message}"
            f"/citations/{citation['ordinal']}/span",
            headers=auth_headers,
        )
        assert span.status_code == 200, span.text
        texts[citation["ordinal"]] = span.json()["text"]
        assert span.json()["document_id"] == citation["document_id"]
        assert span.json()["span_sha256"] == citation["span_sha256"]
    assert texts == {1: "chunk number 0", 2: "chunk number 1"}


def test_an_answer_without_citations_has_an_empty_citation_list(
    api, wired, auth_headers, alice
):
    make_world(alice)
    body = answered(
        wired, api, auth_headers, script=[completed("The sources do not say.", USAGE)]
    ).json()
    assert body["assistant_message"]["citations"] == []
    assert count("message_citations") == 0


def test_a_new_conversation_has_no_title(api, wired, auth_headers, alice):
    make_world(alice)
    body = answered(wired, api, auth_headers).json()
    assert execute(
        "SELECT title FROM conversations WHERE id = :i", i=body["conversation_id"]
    ).one() == (None,)


def test_an_existing_conversation_is_continued_and_its_id_is_kept(
    api, wired, auth_headers, alice
):
    make_world(alice)
    conversation = add_conversation(alice, "Chat")
    add_message(conversation, 1, "user", "earlier question")
    add_message(conversation, 2, "assistant", "earlier answer")
    body = answered(wired, api, auth_headers, conversation_id=conversation).json()
    assert body["conversation_id"] == conversation
    assert (body["user_message"]["seq"], body["assistant_message"]["seq"]) == (3, 4)
    assert count("conversations") == 1


def test_a_provider_is_built_for_the_request_and_closed(
    api, wired, auth_headers, alice
):
    make_world(alice)
    answered(wired, api, auth_headers)
    assert [p.closed for p in wired.created] == [1]


# ---------------------------------------------------------------- replays


def test_a_successful_replay_returns_the_same_messages_without_a_second_answer(
    api, wired, auth_headers, alice
):
    make_world(alice)
    first = answered(wired, api, auth_headers).json()
    before = snapshot()
    messages_before = rows("SELECT * FROM messages ORDER BY id")
    citations_before = rows("SELECT * FROM message_citations ORDER BY id")

    for _ in range(2):  # the script is exhausted: a second generation would raise
        replay = ask(api, auth_headers)
        assert replay.status_code == 200, replay.text
        again = replay.json()
        assert again["replayed"] is True
        assert {**again, "replayed": False} == first

    assert len(wired.provider.calls) == 1
    assert snapshot() == before
    assert rows("SELECT * FROM messages ORDER BY id") == messages_before
    assert rows("SELECT * FROM message_citations ORDER BY id") == citations_before
    assert (count("messages"), count("message_citations")) == (2, 2)


def test_a_replay_in_an_existing_conversation_keeps_the_same_ids(
    api, wired, auth_headers, alice
):
    make_world(alice)
    conversation = add_conversation(alice)
    first = answered(wired, api, auth_headers, conversation_id=conversation).json()
    again = ask(api, auth_headers, conversation_id=conversation).json()
    assert again["replayed"] is True
    assert again["user_message"]["id"] == first["user_message"]["id"]
    assert again["assistant_message"]["id"] == first["assistant_message"]["id"]
    assert count("messages") == 2


def test_another_user_with_the_same_key_never_sees_the_first_users_answer(
    api, wired, auth_headers, alice, make_user
):
    make_world(alice)
    answered(wired, api, auth_headers)
    bob = make_user("bob@example.com")  # no documents of his own
    response = ask(api, bob)
    assert response.status_code == 200
    assert response.json()["status"] == "no_answer"
    assert count("messages") == 2 and len(wired.provider.calls) == 1


def test_a_replay_after_the_conversation_was_deleted_is_a_neutral_404(
    api, wired, auth_headers, alice
):
    make_world(alice)
    body = answered(wired, api, auth_headers).json()
    deleted = api.delete(
        f"/api/v1/conversations/{body['conversation_id']}", headers=auth_headers
    )
    assert deleted.status_code == 204

    replay = ask(api, auth_headers)
    assert (replay.status_code, replay.json()) == (404, {"detail": NOT_FOUND.detail})
    assert len(wired.provider.calls) == 1
    assert count("messages") == 0


def test_a_replay_after_only_the_messages_vanished_is_a_neutral_404(
    api, wired, auth_headers, alice
):
    make_world(alice)
    answered(wired, api, auth_headers)
    execute("DELETE FROM messages")
    row = rows(
        "SELECT status, user_message_id, assistant_message_id FROM chat_requests"
    )
    assert row == [("succeeded", None, None)]  # the database nulled the pointers
    replay = ask(api, auth_headers)
    assert (replay.status_code, replay.json()) == (404, {"detail": NOT_FOUND.detail})


def test_a_replay_in_a_deleted_existing_conversation_is_the_same_404(
    api, wired, auth_headers, alice
):
    make_world(alice)
    conversation = add_conversation(alice)
    answered(wired, api, auth_headers, conversation_id=conversation)
    execute("DELETE FROM conversations WHERE id = :i", i=conversation)
    replay = ask(api, auth_headers, conversation_id=conversation)
    assert (replay.status_code, replay.json()) == (404, {"detail": NOT_FOUND.detail})


# ---------------------------------------------------------------- no answer


def test_the_first_no_context_is_a_200_no_answer_for_a_new_conversation(
    api, wired, auth_headers, alice
):
    response = ask(api, auth_headers)  # nothing is indexed
    assert response.status_code == 200
    assert response.json() == {
        "status": "no_answer",
        "replayed": False,
        "conversation_id": None,
        "detail": NO_ANSWER_DETAIL,
    }
    assert wired.provider.calls == []
    assert rows(
        "SELECT status, error_code, conversation_id, user_message_id,"
        " assistant_message_id FROM chat_requests"
    ) == [("failed", codes.NO_CONTEXT, None, None, None)]
    assert (count("messages"), count("conversations")) == (0, 0)


def test_a_replayed_no_context_is_replayed_true_with_the_same_text(
    api, wired, auth_headers, alice
):
    first = ask(api, auth_headers).json()
    before = snapshot()
    replay = ask(api, auth_headers)
    assert replay.status_code == 200
    assert replay.json() == {**first, "replayed": True}
    assert replay.json()["detail"] == NO_ANSWER_DETAIL
    assert snapshot() == before
    assert wired.provider.calls == []


def test_no_context_in_an_existing_conversation_keeps_its_id(
    api, wired, auth_headers, alice
):
    conversation = add_conversation(alice)
    first = ask(api, auth_headers, conversation_id=conversation)
    assert first.status_code == 200
    assert first.json() == {
        "status": "no_answer",
        "replayed": False,
        "conversation_id": conversation,
        "detail": NO_ANSWER_DETAIL,
    }
    replay = ask(api, auth_headers, conversation_id=conversation).json()
    assert replay == {**first.json(), "replayed": True}
    assert count("messages") == 0


def test_the_no_answer_body_has_no_message_ids(api, wired, auth_headers, alice):
    body = ask(api, auth_headers).json()
    assert set(body) == {"status", "replayed", "conversation_id", "detail"}


# ---------------------------------------------------------------- stored failures


_STORED_STATUS = {
    codes.CONVERSATION_NOT_FOUND: 404,
    codes.QUOTA_EXCEEDED: 429,
    codes.PROVIDER_RATE_LIMITED: 503,
    codes.PROVIDER_TIMEOUT: 504,
    codes.PROVIDER_UNAVAILABLE: 502,
    codes.PROVIDER_REJECTED: 502,
    codes.INVALID_RESPONSE: 502,
    codes.LEASE_EXPIRED: 500,
    codes.INTERNAL_ERROR: 500,
}


def test_every_error_code_but_no_context_has_a_pinned_status():
    assert set(_STORED_STATUS) == set(codes.ALL_ERROR_CODES) - {codes.NO_CONTEXT}


@pytest.mark.parametrize("code", sorted(_STORED_STATUS))
def test_a_failed_replay_uses_the_stored_code_and_its_c10_3_mapping(
    api, wired, auth_headers, alice, code
):
    registered = register(alice)
    assert registered.outcome is RegistrationOutcome.CREATED
    fail_request(registered.request_id, code)
    before = snapshot()

    response = ask(api, auth_headers)

    mapping = map_error_code(code)
    assert response.status_code == _STORED_STATUS[code] == mapping.status_code
    assert response.json() == {"detail": mapping.detail}
    assert wired.provider.calls == []
    assert snapshot() == before


def test_a_provider_failure_is_mapped_on_the_first_call_and_replayed_after(
    api, wired, auth_headers, alice
):
    make_world(alice)
    wired.provider._script.append(unusable())
    first = ask(api, auth_headers)
    mapping = map_error_code(codes.INVALID_RESPONSE)
    assert (first.status_code, first.json()) == (502, {"detail": mapping.detail})

    replay = ask(api, auth_headers)
    assert (replay.status_code, replay.json()) == (502, {"detail": mapping.detail})
    assert len(wired.provider.calls) == 1
    assert count("messages") == 0


@pytest.mark.parametrize(
    ("content", "citations"),
    [
        ("The first chunk says so [9].", 0),
        ("The first chunk says so [1] and [[9]1].", 1),
    ],
    ids=["invalid_only_beside_text", "mixed"],
)
def test_invalid_markers_are_published_verbatim_and_replay_identically(
    api, wired, auth_headers, alice, content, citations
):
    make_world(alice)
    wired.provider._script.append(completed(content, USAGE))

    first = ask(api, auth_headers)
    assert first.status_code == 200, first.text
    first_body = first.json()
    assert first_body["status"] == "answered"
    assert first_body["replayed"] is False
    ((role, stored),) = rows(
        "SELECT role, content FROM messages WHERE role = 'assistant'"
    )
    assert (role, stored) == ("assistant", content)
    ((request_id, status),) = rows("SELECT id, status FROM chat_requests")
    assert status == "succeeded"
    assert [(a.status, a.charged_tokens) for a in attempt_history(request_id)] == [
        ("succeeded", 70)
    ]
    assert (count("messages"), count("message_citations")) == (2, citations)
    before = snapshot()
    citations_before = rows("SELECT * FROM message_citations ORDER BY id")

    replay = ask(api, auth_headers)
    assert replay.status_code == 200, replay.text
    replay_body = replay.json()
    assert replay_body["replayed"] is True
    # The replay differs from the first response in the replayed flag only.
    assert {**replay_body, "replayed": False} == first_body
    for message in ("user_message", "assistant_message"):
        assert replay_body[message] == first_body[message]  # id, seq, role, content, citations
    assert replay_body["assistant_message"]["content"] == content
    assert len(replay_body["assistant_message"]["citations"]) == citations
    assert len(wired.provider.calls) == 1
    assert snapshot() == before
    assert rows("SELECT * FROM message_citations ORDER BY id") == citations_before


def test_an_answer_of_only_invalid_markers_is_a_502_and_replays_identically(
    api, wired, auth_headers, alice
):
    make_world(alice)
    wired.provider._script.append(completed("[9]", USAGE))
    detail = map_error_code(codes.INVALID_RESPONSE).detail

    first = ask(api, auth_headers)
    assert (first.status_code, first.json()) == (502, {"detail": detail})
    ((request_id, status, error_code),) = rows(
        "SELECT id, status, error_code FROM chat_requests"
    )
    assert (status, error_code) == ("failed", codes.INVALID_RESPONSE)
    assert [(a.status, a.charged_tokens) for a in attempt_history(request_id)] == [
        ("failed_with_usage", 70)
    ]
    before = snapshot()

    replay = ask(api, auth_headers)
    assert (replay.status_code, replay.content) == (first.status_code, first.content)
    assert len(wired.provider.calls) == 1
    assert snapshot() == before
    assert (count("messages"), count("message_citations")) == (0, 0)


def test_a_rate_limited_provider_is_a_503(api, wired, auth_headers, alice):
    make_world(alice)
    wired.provider._script.append(rate_limited())  # no retry-after: no sleep, no retry
    response = ask(api, auth_headers)
    assert response.status_code == 503
    assert response.json() == {
        "detail": map_error_code(codes.PROVIDER_RATE_LIMITED).detail
    }


# ---------------------------------------------------------------- conflicts and recovery


def test_the_same_key_with_another_question_is_a_409_and_changes_nothing(
    api, wired, auth_headers, alice
):
    make_world(alice)
    answered(wired, api, auth_headers)
    before = snapshot()
    response = ask(api, auth_headers, question="A different question?")
    assert (response.status_code, response.json()) == (
        409,
        {"detail": KEY_REUSED.detail},
    )
    assert snapshot() == before
    assert len(wired.provider.calls) == 1


def test_the_same_key_for_another_conversation_is_a_409(
    api, wired, auth_headers, alice
):
    make_world(alice)
    conversation = add_conversation(alice)
    answered(wired, api, auth_headers)
    response = ask(api, auth_headers, conversation_id=conversation)
    assert (response.status_code, response.json()) == (
        409,
        {"detail": KEY_REUSED.detail},
    )


def test_an_in_progress_request_with_a_live_attempt_is_a_409_and_writes_nothing(
    api, wired, auth_headers, alice
):
    make_world(alice)
    registered = register(alice)
    add_attempt(registered.request_id, "running")  # started, lease live
    before = snapshot()

    response = ask(api, auth_headers)

    assert (response.status_code, response.json()) == (
        409,
        {"detail": IN_PROGRESS.detail},
    )
    assert wired.provider.calls == []
    assert snapshot() == before


def test_a_stale_unstarted_attempt_is_recovered_and_this_call_answers(
    api, wired, auth_headers, alice
):
    make_world(alice)
    registered = register(alice)
    add_attempt(
        registered.request_id, "running", started=None, reserved=300, lease_delta=-HOUR
    )

    response = answered(wired, api, auth_headers)

    body = response.json()
    assert (body["status"], body["replayed"]) == (
        "answered",
        False,
    )  # this call generated it
    assert len(wired.provider.calls) == 1
    history = [
        (a.attempt_number, a.status) for a in attempt_history(registered.request_id)
    ]
    assert history == [(1, "abandoned"), (2, "succeeded")]
    assert count("messages") == 2


def test_a_stale_started_attempt_is_finalized_not_answered_409(
    api, wired, auth_headers, alice
):
    make_world(alice)
    registered = register(alice)
    add_attempt(registered.request_id, "running")  # the provider may have been reached
    expire_lease(attempt_history(registered.request_id)[0].id)

    response = ask(api, auth_headers)

    mapping = map_error_code(codes.LEASE_EXPIRED)
    assert (response.status_code, response.json()) == (500, {"detail": mapping.detail})
    assert wired.provider.calls == []  # never a second generation after a started one
    assert rows("SELECT status, error_code FROM chat_requests") == [
        ("failed", codes.LEASE_EXPIRED)
    ]
    replay = ask(api, auth_headers)  # the key now replays the stored failure
    assert (replay.status_code, replay.json()) == (500, {"detail": mapping.detail})


# ---------------------------------------------------------------- the dependency chain


def test_authentication_comes_first_and_registers_nothing(api, wired, alice):
    response = api.post(
        "/api/v1/ask", json={"question": QUESTION}, headers={"Idempotency-Key": KEY}
    )
    assert response.status_code == 401
    assert count("chat_requests") == 0 and wired.created == []


@pytest.mark.parametrize(
    "body",
    [{}, {"question": 5}, {"question": " "}, {"question": "q" * 2001}],
    ids=["empty", "wrong-type", "blank", "long"],
)
def test_an_invalid_body_is_a_422_and_registers_nothing(
    api, wired, auth_headers, alice, body
):
    response = api.post(
        "/api/v1/ask", json=body, headers={**auth_headers, "Idempotency-Key": KEY}
    )
    assert response.status_code == 422
    assert count("chat_requests") == 0 and wired.created == []


def test_a_missing_or_invalid_key_is_a_422_and_registers_nothing(
    api, wired, auth_headers, alice
):
    missing = api.post("/api/v1/ask", json={"question": QUESTION}, headers=auth_headers)
    invalid = ask(api, auth_headers, key="bad key")
    assert (missing.status_code, invalid.status_code) == (422, 422)
    assert count("chat_requests") == 0


def test_a_foreign_or_missing_conversation_is_a_neutral_404_and_registers_nothing(
    api, wired, auth_headers, alice, make_user
):
    make_user("bob@example.com")
    foreign = add_conversation(user_id("bob@example.com"))
    for conversation in (foreign, 999999):
        response = ask(api, auth_headers, conversation_id=conversation)
        assert (response.status_code, response.json()) == (
            404,
            {"detail": NOT_FOUND.detail},
        )
    assert count("chat_requests") == 0 and wired.created == []


def test_a_readiness_failure_is_a_503_and_registers_nothing(
    api, wired, auth_headers, alice, monkeypatch
):
    def not_ready():
        raise ChatConfigError("SECRET-CONFIG-TEXT")

    monkeypatch.setattr(chat_deps, "get_ready_chat_settings", not_ready)
    response = ask(api, auth_headers)
    assert response.status_code == 503
    assert "SECRET-CONFIG-TEXT" not in response.text
    assert count("chat_requests") == 0


def test_the_session_has_no_open_transaction_when_each_service_starts(
    api, wired, auth_headers, alice, monkeypatch
):
    make_world(alice)
    seen = []

    def spy(name, function):
        def wrapper(db, *args, **kwargs):
            seen.append((name, db.in_transaction()))
            return function(db, *args, **kwargs)

        return wrapper

    monkeypatch.setattr(
        chat_api, "register_request", spy("register", chat_api.register_request)
    )
    monkeypatch.setattr(
        chat_api, "run_chat_pipeline", spy("pipeline", chat_api.run_chat_pipeline)
    )
    answered(wired, api, auth_headers)
    assert seen == [("register", False), ("pipeline", False)]


def test_the_fingerprint_is_the_stable_chat_ask_with_no_options(
    api, wired, auth_headers, alice
):
    make_world(alice)
    answered(wired, api, auth_headers)
    stored = rows("SELECT request_sha256 FROM chat_requests")
    assert stored == [(canonical_request_sha256("chat.ask", None, QUESTION, {}),)]


# ---------------------------------------------------------------- failures never leak


def test_a_provider_exception_is_a_generic_500_without_its_text(
    api, wired, auth_headers, alice
):
    make_world(alice)
    wired.provider._script.append(RuntimeError("SECRET-PROVIDER-TEXT api key gsk_123"))
    response = ask(api, auth_headers)
    assert response.status_code == 500
    assert response.json() == {"detail": "Internal server error"}
    assert "SECRET" not in response.text and "gsk_" not in response.text
    assert [p.closed for p in wired.created] == [1]
    assert count("messages") == 0


def test_an_unexpected_exception_in_the_endpoint_is_a_generic_500(
    api, wired, auth_headers, alice, monkeypatch
):
    def boom(*args, **kwargs):
        raise RuntimeError("SECRET-PIPELINE-TEXT")

    monkeypatch.setattr(chat_api, "run_chat_pipeline", boom)
    response = ask(api, auth_headers)
    assert response.status_code == 500
    assert response.json() == {"detail": "Internal server error"}
    assert "SECRET" not in response.text
    assert [p.closed for p in wired.created] == [1]


# ---------------------------------------------------------------- rate limit


def test_the_ask_route_is_limited_to_five_requests_a_minute(
    api, wired, auth_headers, alice
):
    make_world(alice)
    answered(wired, api, auth_headers)
    limiter.reset()
    limiter.enabled = (
        True  # the conftest fixture switches it off and restores it afterwards
    )
    statuses = [ask(api, auth_headers).status_code for _ in range(6)]
    assert statuses == [200, 200, 200, 200, 200, 429]
    assert len(wired.provider.calls) == 1  # five replays and nothing generated


def test_the_openapi_response_describes_both_success_shapes(client):
    schema = client.get("/openapi.json").json()
    operation = schema["paths"]["/api/v1/ask"]["post"]
    ok = operation["responses"]["200"]["content"]["application/json"]["schema"]
    assert ok["discriminator"]["propertyName"] == "status"
    assert {r["$ref"].rsplit("/", 1)[1] for r in ok["oneOf"]} == {
        "AskAnsweredResponse",
        "AskNoAnswerResponse",
    }


# ---------------------------------------------------------------- answer attribution (CP5)


@pytest.fixture
def tagged(wired, monkeypatch):
    """Answer tags on, for this test only: the build's activation lock stays closed."""
    monkeypatch.setattr(chat_config, "ANSWER_TAGS_ACTIVATION_APPROVED", True)
    settings = ChatSettings(
        groq_api_key=SecretStr("not-a-real-key"),
        daily_token_limit=10_000_000,
        model="m",
        answer_tags_enabled=True,
    )
    monkeypatch.setattr(chat_deps, "get_ready_chat_settings", lambda: settings)
    return wired


@pytest.mark.parametrize(
    ("label", "body", "attribution"),
    [
        ("documents", "It says so [1].", {"source": "documents", "issue": None}),
        ("unknown", "Not covered.", {"source": "unknown", "issue": None}),
        (
            "documents",
            "It says so [1] and [9].",
            {"source": "unlabelled", "issue": "invalid_citation"},
        ),
    ],
)
def test_a_new_answer_its_replay_and_the_history_report_the_same_attribution(
    api, tagged, auth_headers, alice, label, body, attribution
):
    make_world(alice)
    reply = f"<<<ANSWER {label}>>>\n{body}\n<<<END ANSWER>>>"
    first = answered(tagged, api, auth_headers, [completed(reply, USAGE)]).json()
    assert first["user_message"]["attribution"] is None
    assert first["assistant_message"]["attribution"] == attribution
    assert first["assistant_message"]["content"] == body

    replay = ask(api, auth_headers).json()
    assert replay["replayed"] is True
    assert {**replay, "replayed": False} == first

    history = api.get(
        f"/api/v1/conversations/{first['conversation_id']}/messages",
        headers=auth_headers,
    ).json()
    assert history == [first["user_message"], first["assistant_message"]]
