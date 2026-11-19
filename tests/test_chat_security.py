"""C10.5 security regression tests for POST /api/v1/ask.

Tests only: they pin properties the C10.1-C10.4 code already has. The real application, the
real C9 pipeline and the real database (documind_test) run; only the embedding model (a fake),
the Groq provider (a scripted fake) and the readiness check (fixed settings) are replaced, the
way tests/test_chat_api.py does it. No Groq, no model download.

    1  two users, one key, one question: nothing crosses between them
    2  a second request during live generation is a 409 and only one answer is generated
    3  invalid, expired, deleted-user and subject-less tokens are 401 and start nothing
    4  a 404 for a foreign conversation does not consume the idempotency key
    5  logs of a success, a provider failure and a readiness failure hold no private text
    6  four simultaneous registrations of one key: one winner, three 409s, one generation
    7  a stored key reused with a foreign or missing conversation is a neutral 404 for both owners
    8  a foreign and a missing conversation are indistinguishable (status, body, headers)
    9  logs of 401, 404, 409, 422 and replay hold no private text
    10 each answer's citations are rows of its own assistant message, in its own conversation
"""

import hashlib
import logging
import threading
from concurrent.futures import FIRST_COMPLETED, ThreadPoolExecutor, wait
from datetime import datetime, timedelta, timezone
from types import SimpleNamespace

import numpy as np
import pytest
from fastapi.testclient import TestClient
from jose import jwt
from pydantic import SecretStr

from app.api import chat_deps
from app.api.chat_errors import IN_PROGRESS, NOT_FOUND
from app.core.chat_config import ChatConfigError, ChatSettings
from app.core.config import settings
from app.main import app
from app.rag.chat_provider import ProviderUsage, completed
from tests.chat_fakes import ScriptedProvider
from tests.chat_pipeline_db import execute, rows, snapshot

SETTINGS = ChatSettings(
    groq_api_key=SecretStr("not-a-real-key"), daily_token_limit=10_000_000, model="m"
)
USAGE = ProviderUsage(prompt_tokens=50, completion_tokens=20)
QUESTION = "What does the document say?"
KEY = "shared-key-1"
WAIT = 15  # seconds: an upper bound for every synchronization wait, never a pause


# ---------------------------------------------------------------- seeding and helpers


def user_id(email):
    return execute("SELECT id FROM users WHERE email = :e", e=email).scalar_one()


def vector_literal(index):
    values = [0.0] * 384
    values[0] = 1.0
    values[1] = 0.1 * index  # chunk 0 is nearest to the query, then 1, then 2
    return "[" + ",".join(str(v) for v in values) + "]"


def make_world(owner, label, chunks=3):
    """An indexed document whose text carries ``label``, so content can be traced to its owner."""
    texts = [f"{label} chunk {i}" for i in range(chunks)]
    full = "".join(t.ljust(100) for t in texts)
    document = execute(
        "INSERT INTO documents (filename, owner_id, source_version, source_sha256,"
        " indexing_status, indexed_source_version, indexed_signature,"
        " indexed_embedding_id, indexed_at, extracted_text)"
        " VALUES (:f, :o, 1, :s, 'indexed', 1, 'sig', 'emb', now(), :x) RETURNING id",
        f=f"{label}.txt",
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


def add_conversation(owner):
    return execute(
        "INSERT INTO conversations (owner_id) VALUES (:o) RETURNING id", o=owner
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


def count(table):
    return rows(f"SELECT count(*) FROM {table}")[0][0]


class _Provider:
    """What the factory hands out per request: delegates to one shared script."""

    def __init__(self, shared):
        self._shared = shared

    def generate(self, system_message, user_message):
        return self._shared.generate(system_message, user_message)

    def close(self):
        pass


class FakeEmbedder:
    embedding_id = "emb"

    def embed_query(self, text):
        vector = np.zeros(384, dtype=np.float32)
        vector[0] = 1.0
        return vector


@pytest.fixture
def wired(monkeypatch):
    """The three outside collaborators, replaced and counted."""
    shared = ScriptedProvider([])
    seen = SimpleNamespace(provider=shared, readiness=0, embedders=0, providers=0)

    def readiness():
        seen.readiness += 1
        return SETTINGS

    def embedder():
        seen.embedders += 1
        return FakeEmbedder()

    def factory(settings_):
        seen.providers += 1
        return _Provider(shared)

    monkeypatch.setattr(chat_deps, "get_ready_chat_settings", readiness)
    monkeypatch.setattr(chat_deps, "get_embedder", embedder)
    monkeypatch.setattr(chat_deps, "create_chat_provider", factory)
    return seen


@pytest.fixture
def api():
    return TestClient(app, raise_server_exceptions=False)


def ask(client, headers, key=KEY, question=QUESTION, **body):
    return client.post(
        "/api/v1/ask",
        json={"question": question, **body},
        headers={**headers, "Idempotency-Key": key},
    )


def started_nothing(wired):
    return (wired.readiness, wired.embedders, wired.providers) == (0, 0, 0)


# ---------------------------------------------------------------- 1. cross-user replay


def test_each_user_replays_only_their_own_answer_for_the_same_key(
    api, wired, make_user
):
    alice, bob = make_user("alice@example.com"), make_user("bob@example.com")
    alice_id, bob_id = user_id("alice@example.com"), user_id("bob@example.com")
    alice_doc = make_world(alice_id, "ALICE-DOC")
    bob_doc = make_world(bob_id, "BOB-DOC")
    wired.provider._script.extend(
        [completed("ALICE-ANSWER [1]", USAGE), completed("BOB-ANSWER [1]", USAGE)]
    )

    first_alice = ask(api, alice)
    first_bob = ask(api, bob)  # same key, same question, another owner
    assert (first_alice.status_code, first_bob.status_code) == (200, 200)
    a, b = first_alice.json(), first_bob.json()

    # Bob's call was a fresh request of his own, not a replay of Alice's.
    assert (a["replayed"], b["replayed"]) == (False, False)
    assert len(wired.provider.calls) == 2
    # Retrieval is owner-scoped: each prompt carries only its own owner's chunk text.
    assert "ALICE-DOC chunk" in wired.provider.calls[0][1]
    assert "BOB-DOC" not in wired.provider.calls[0][1]
    assert "BOB-DOC chunk" in wired.provider.calls[1][1]
    assert "ALICE-DOC" not in wired.provider.calls[1][1]

    # Identifiers are disjoint.
    assert a["conversation_id"] != b["conversation_id"]
    a_ids = {a["user_message"]["id"], a["assistant_message"]["id"]}
    b_ids = {b["user_message"]["id"], b["assistant_message"]["id"]}
    assert not a_ids & b_ids
    (a_cite,) = a["assistant_message"]["citations"]
    (b_cite,) = b["assistant_message"]["citations"]
    assert (a_cite["document_id"], b_cite["document_id"]) == (alice_doc, bob_doc)

    # Content is disjoint.
    assert a["assistant_message"]["content"] == "ALICE-ANSWER [1]"
    assert b["assistant_message"]["content"] == "BOB-ANSWER [1]"
    assert "ALICE" not in first_bob.text and "BOB" not in first_alice.text

    # The database agrees: each conversation, and every document its citations point at,
    # belongs to the one user who asked.
    assert sorted(rows("SELECT owner_id FROM chat_requests")) == sorted(
        [(alice_id,), (bob_id,)]
    )
    assert rows("SELECT c.id, c.owner_id FROM conversations c ORDER BY c.id") == sorted(
        [(a["conversation_id"], alice_id), (b["conversation_id"], bob_id)]
    )
    crossed = rows(
        "SELECT mc.id FROM message_citations mc"
        " JOIN messages m ON m.id = mc.message_id"
        " JOIN conversations c ON c.id = m.conversation_id"
        " JOIN documents d ON d.id = mc.document_id"
        " WHERE c.owner_id <> d.owner_id"
    )
    assert crossed == []

    # Replays return each user's own stored answer and generate nothing more.
    before = snapshot()
    replay_alice, replay_bob = ask(api, alice).json(), ask(api, bob).json()
    assert replay_alice == {**a, "replayed": True}
    assert replay_bob == {**b, "replayed": True}
    assert len(wired.provider.calls) == 2
    assert snapshot() == before

    # Neither user can read the other's conversation, messages or citation text.
    mine = a["assistant_message"]["id"]
    assert api.get(
        f"/api/v1/conversations/{a['conversation_id']}", headers=bob
    ).json() == {"detail": "Conversation not found"}
    assert (
        api.get(
            f"/api/v1/conversations/{a['conversation_id']}/messages", headers=bob
        ).status_code
        == 404
    )
    span = api.get(
        f"/api/v1/conversations/{a['conversation_id']}/messages/{mine}"
        "/citations/1/span",
        headers=bob,
    )
    assert (span.status_code, span.json()) == (404, {"detail": "Not found"})
    assert [c["id"] for c in api.get("/api/v1/conversations", headers=bob).json()] == [
        b["conversation_id"]
    ]


# ---------------------------------------------------------------- 2. live generation


def test_a_second_post_during_live_generation_is_409_and_one_answer_exists(
    api, wired, auth_headers
):
    owner = user_id("alice@example.com")
    make_world(owner, "DOC")
    wired.provider._script.append(completed("The one answer [1].", USAGE))
    generating, release = threading.Event(), threading.Event()

    def hold_generation(call_number):
        generating.set()  # the attempt is running and the provider is being called
        assert release.wait(WAIT), "the test never released the generation"

    wired.provider._on_call = hold_generation
    pool = ThreadPoolExecutor(max_workers=1)
    try:
        first = pool.submit(
            lambda: ask(TestClient(app, raise_server_exceptions=False), auth_headers)
        )
        assert generating.wait(WAIT), "generation never started"

        second = ask(api, auth_headers)  # same key and body while the first is live
        assert (second.status_code, second.json()) == (
            409,
            {"detail": IN_PROGRESS.detail},
        )
        assert (
            count("messages") == 0
        )  # nothing published yet, nothing written by the 409
        assert len(wired.provider.calls) == 1
    finally:
        release.set()
        pool.shutdown(wait=True, cancel_futures=False)

    result = first.result(timeout=WAIT)
    assert result.status_code == 200, result.text
    body = result.json()
    assert (body["status"], body["replayed"]) == ("answered", False)

    # One request, one attempt, one generation, one pair of messages; the key then replays.
    assert len(wired.provider.calls) == 1
    assert (count("chat_requests"), count("chat_request_attempts")) == (1, 1)
    assert rows("SELECT status FROM chat_request_attempts") == [("succeeded",)]
    assert count("messages") == 2
    replay = ask(api, auth_headers)
    assert replay.status_code == 200
    assert replay.json() == {**body, "replayed": True}
    assert len(wired.provider.calls) == 1


# ---------------------------------------------------------------- 3. bad tokens


def _token(email="alice@example.com", *, expires_in=timedelta(minutes=5), subject=True):
    claims = {
        "exp": datetime.now(timezone.utc) + expires_in  # noqa: UP017 - like the rest of the repo
    }
    if subject:
        claims["sub"] = email
    return jwt.encode(claims, settings.secret_key, algorithm=settings.algorithm)


@pytest.mark.parametrize("case", ["invalid", "expired", "deleted-user", "no-subject"])
def test_a_bad_token_is_401_on_ask_and_starts_nothing(api, wired, make_user, case):
    owner_headers = make_user("alice@example.com")
    make_world(user_id("alice@example.com"), "DOC")
    if case == "invalid":
        headers = {"Authorization": "Bearer not-a-token"}
    elif case == "expired":
        token = _token(expires_in=timedelta(minutes=-5))
        headers = {"Authorization": f"Bearer {token}"}
    elif case == "no-subject":
        headers = {"Authorization": f"Bearer {_token(subject=False)}"}
    else:
        gone = make_user("gone@example.com")
        assert api.delete("/api/v1/auth/me", headers=gone).status_code == 204
        headers = gone
    before = snapshot()

    response = ask(api, headers)

    assert response.status_code == 401
    assert response.json()["detail"] in {"Invalid or expired token", "User not found"}
    assert count("chat_requests") == 0  # nothing registered
    assert started_nothing(wired)  # no readiness check, embedder or provider
    assert wired.provider.calls == []
    assert snapshot() == before
    # The valid user next door is unaffected: the same key works for the real owner.
    wired.provider._script.append(completed("Fine [1].", USAGE))
    assert ask(api, owner_headers).status_code == 200


# ---------------------------------------------------------------- 4. the key is not burned


@pytest.mark.parametrize("target", ["foreign", "missing"])
def test_a_foreign_conversation_404_does_not_consume_the_key(
    api, wired, make_user, target
):
    alice, _bob = make_user("alice@example.com"), make_user("bob@example.com")
    alice_id, bob_id = user_id("alice@example.com"), user_id("bob@example.com")
    make_world(alice_id, "ALICE-DOC")
    bobs = add_conversation(bob_id)
    add_message(bobs, 1, "user", "bob question")
    add_message(bobs, 2, "assistant", "bob answer")
    conversation = bobs if target == "foreign" else 999999
    before = snapshot()
    bob_messages = rows("SELECT id, seq, role, content FROM messages ORDER BY id")

    for _ in range(2):  # the key is still unused, so the second 404 is not a 409
        refused = ask(api, alice, conversation_id=conversation)
        assert (refused.status_code, refused.json()) == (
            404,
            {"detail": NOT_FOUND.detail},
        )
    assert count("chat_requests") == 0
    assert snapshot() == before
    assert (
        rows("SELECT id, seq, role, content FROM messages ORDER BY id") == bob_messages
    )
    assert started_nothing(wired)

    # The same key, now for a new conversation of her own, still registers and answers.
    wired.provider._script.append(completed("Alice's answer [1].", USAGE))
    answered = ask(api, alice)
    assert answered.status_code == 200, answered.text
    body = answered.json()
    assert (body["status"], body["replayed"]) == ("answered", False)
    assert rows("SELECT owner_id, creates_conversation FROM chat_requests") == [
        (alice_id, True)
    ]
    assert rows(
        "SELECT owner_id FROM conversations WHERE id = :i", i=body["conversation_id"]
    ) == [(alice_id,)]
    assert rows("SELECT count(*) FROM messages WHERE conversation_id = :c", c=bobs) == [
        (2,)
    ]


# ---------------------------------------------------------------- 5. log hygiene


def test_ask_logs_hold_no_question_answer_chunk_token_key_or_secret(
    api, wired, auth_headers, monkeypatch, caplog
):
    owner = user_id("alice@example.com")
    make_world(owner, "SECRET-CHUNK-MARKER")
    question = "SECRET-QUESTION-MARKER what does it say?"
    bearer = auth_headers["Authorization"].split(" ", 1)[1]
    caplog.set_level(logging.DEBUG)

    # success
    wired.provider._script.append(completed("SECRET-ANSWER-MARKER [1]", USAGE))
    ok = ask(api, auth_headers, key="secret-key-success", question=question)
    assert (ok.status_code, ok.json()["status"]) == (200, "answered")
    pipeline_records = [r for r in caplog.records if r.name == "documind"]
    assert any("answered" in r.getMessage() for r in pipeline_records)

    # provider failure
    mark = len(caplog.records)
    wired.provider._script.append(RuntimeError("SECRET-PROVIDER-TEXT gsk_SECRETKEY"))
    failed = ask(api, auth_headers, key="secret-key-provider", question=question)
    assert (failed.status_code, failed.json()) == (
        500,
        {"detail": "Internal server error"},
    )
    assert any("provider raised" in r.getMessage() for r in caplog.records[mark:])

    # readiness failure
    mark = len(caplog.records)

    def not_ready():
        raise ChatConfigError("SECRET-CONFIG-TEXT")

    monkeypatch.setattr(chat_deps, "get_ready_chat_settings", not_ready)
    unready = ask(api, auth_headers, key="secret-key-readiness", question=question)
    assert unready.status_code == 503
    assert any("chat is not ready" in r.getMessage() for r in caplog.records[mark:])

    # none of it reached any log record, message or formatted text
    logged = caplog.text + "\n".join(
        r.getMessage() + repr(r.args) + str(r.exc_text) for r in caplog.records
    )
    for forbidden in (
        "SECRET-QUESTION-MARKER",
        "SECRET-ANSWER-MARKER",
        "SECRET-CHUNK-MARKER",
        "SECRET-PROVIDER-TEXT",
        "gsk_SECRETKEY",
        "SECRET-CONFIG-TEXT",
        "secret-key-success",
        "secret-key-provider",
        "secret-key-readiness",
        "not-a-real-key",
        bearer,
    ):
        assert forbidden not in logged, forbidden


# ---------------------------------------------------------------- 6. simultaneous registration


def test_four_simultaneous_requests_with_one_key_register_and_generate_once(
    wired, auth_headers
):
    owner = user_id("alice@example.com")
    make_world(owner, "DOC")
    wired.provider._script.append(completed("The one answer [1].", USAGE))
    generating, release = threading.Event(), threading.Event()
    barrier = threading.Barrier(4)

    def hold_generation(call_number):
        generating.set()
        assert release.wait(WAIT), "the test never released the generation"

    wired.provider._on_call = hold_generation

    def attempt():
        client = TestClient(app, raise_server_exceptions=False)
        barrier.wait(timeout=WAIT)  # all four leave the line together
        return ask(client, auth_headers)

    pool = ThreadPoolExecutor(max_workers=4)
    try:
        futures = {pool.submit(attempt) for _ in range(4)}
        assert generating.wait(WAIT), "no request reached the provider"
        # The provider holds the winner, so only the three losers can finish.
        done = set()
        while len(done) < 3:
            finished, _pending = wait(
                futures - done, timeout=WAIT, return_when=FIRST_COMPLETED
            )
            assert finished, "the losing requests never returned"
            done |= finished
        assert len(done) == 3 and not release.is_set()
        losers = [f.result() for f in done]
        assert [(r.status_code, r.json()) for r in losers] == [
            (409, {"detail": IN_PROGRESS.detail})
        ] * 3
        assert len(wired.provider.calls) == 1
        assert count("messages") == 0  # nothing published while the winner is held
    finally:
        release.set()
        pool.shutdown(wait=True, cancel_futures=False)

    (winner,) = [f.result() for f in futures - done]
    assert winner.status_code == 200, winner.text
    body = winner.json()
    assert (body["status"], body["replayed"]) == ("answered", False)
    assert len(wired.provider.calls) == 1
    assert (count("chat_requests"), count("chat_request_attempts")) == (1, 1)
    assert rows("SELECT status FROM chat_request_attempts") == [("succeeded",)]
    assert count("messages") == 2
    assert count("conversations") == 1


# ---------------------------------------------------------------- 7. a stored key, a foreign target


def test_a_stored_key_reused_with_a_foreign_or_missing_conversation_is_a_neutral_404(
    api, wired, make_user
):
    alice, bob = make_user("alice@example.com"), make_user("bob@example.com")
    alice_id, bob_id = user_id("alice@example.com"), user_id("bob@example.com")
    make_world(alice_id, "ALICE-DOC")
    bobs = add_conversation(bob_id)
    add_message(bobs, 1, "user", "bob question")
    add_message(bobs, 2, "assistant", "bob answer")
    wired.provider._script.append(completed("Alice's answer [1].", USAGE))
    first = ask(api, alice)  # Alice stores KEY with a new conversation
    assert first.status_code == 200, first.text
    stored = first.json()
    alices = stored["conversation_id"]
    before = snapshot()
    calls = len(wired.provider.calls)

    cases = [
        (alice, bobs),  # Alice -> Bob's conversation
        (alice, 999999),  # Alice -> missing
        (bob, alices),  # Bob -> Alice's conversation
        (bob, 999999),  # Bob -> missing
    ]
    for headers, conversation in cases:
        refused = ask(api, headers, conversation_id=conversation)
        assert (refused.status_code, refused.json()) == (
            404,
            {"detail": NOT_FOUND.detail},
        )  # not a replay, not a 409

    assert snapshot() == before
    assert len(wired.provider.calls) == calls
    # The stored key still replays for its owner, byte for byte.
    replay = ask(api, alice)
    assert replay.status_code == 200
    assert replay.json() == {**stored, "replayed": True}
    assert len(wired.provider.calls) == calls
    assert snapshot() == before


# ---------------------------------------------------------------- 8. indistinguishable 404s


def _comparable_headers(response):
    return {
        k.lower(): v for k, v in response.headers.items() if k.lower() != "x-request-id"
    }


def test_a_foreign_and_a_missing_conversation_give_the_same_response(
    api, wired, make_user
):
    alice, _bob = make_user("alice@example.com"), make_user("bob@example.com")
    make_world(user_id("alice@example.com"), "ALICE-DOC")
    bobs = add_conversation(user_id("bob@example.com"))
    add_message(bobs, 1, "user", "bob question")

    foreign = ask(api, alice, key="probe-foreign", conversation_id=bobs)
    missing = ask(api, alice, key="probe-missing", conversation_id=bobs + 1000)

    assert foreign.status_code == missing.status_code == 404
    assert foreign.content == missing.content
    assert foreign.json() == {"detail": NOT_FOUND.detail}
    assert _comparable_headers(foreign) == _comparable_headers(missing)
    assert started_nothing(wired)
    assert count("chat_requests") == 0


# ---------------------------------------------------------------- 9. log hygiene, other paths


def test_401_404_409_422_and_replay_logs_hold_no_private_text(
    api, wired, make_user, caplog
):
    alice, bob = make_user("alice@example.com"), make_user("bob@example.com")
    alice_id, bob_id = user_id("alice@example.com"), user_id("bob@example.com")
    make_world(alice_id, "SECRET-CHUNK-MARKER")
    bobs = add_conversation(bob_id)
    add_message(bobs, 1, "user", "SECRET-BOB-MESSAGE")
    bearers = [h["Authorization"].split(" ", 1)[1] for h in (alice, bob)]
    caplog.set_level(logging.DEBUG)
    first_q = "SECRET-QUESTION-ONE what does it say?"
    other_q = "SECRET-QUESTION-TWO what else?"

    wired.provider._script.append(completed("SECRET-ANSWER-MARKER [1]", USAGE))
    assert ask(api, alice, key="secret-key-a", question=first_q).status_code == 200
    # replay
    replay = ask(api, alice, key="secret-key-a", question=first_q)
    assert (replay.status_code, replay.json()["replayed"]) == (200, True)
    # 409: the same key with a different body
    clash = ask(api, alice, key="secret-key-a", question=other_q)
    assert clash.status_code == 409
    # 404: a conversation that is not hers
    foreign = ask(
        api, alice, key="secret-key-b", question=other_q, conversation_id=bobs
    )
    assert foreign.status_code == 404
    # 401: a bad token
    unauth = ask(
        api,
        {"Authorization": "Bearer secret-bad-token"},
        key="secret-key-c",
        question=other_q,
    )
    assert unauth.status_code == 401
    # 422: a valid question without the Idempotency-Key header
    invalid = api.post("/api/v1/ask", json={"question": other_q}, headers=alice)
    assert invalid.status_code == 422
    assert len(wired.provider.calls) == 1

    assert len(caplog.records) > 0  # the middleware logged every request
    logged = caplog.text + "\n".join(
        r.getMessage() + repr(r.args) + str(r.exc_text) for r in caplog.records
    )
    for forbidden in (
        "SECRET-QUESTION-ONE",
        "SECRET-QUESTION-TWO",
        "SECRET-ANSWER-MARKER",
        "SECRET-CHUNK-MARKER",
        "SECRET-BOB-MESSAGE",
        "secret-key-a",
        "secret-key-b",
        "secret-key-c",
        "secret-bad-token",
        "not-a-real-key",
        *bearers,
    ):
        assert forbidden not in logged, forbidden


# ---------------------------------------------------------------- 10. citation readback


def test_each_answers_citations_belong_to_its_own_assistant_message(
    api, wired, make_user
):
    alice, bob = make_user("alice@example.com"), make_user("bob@example.com")
    alice_id, bob_id = user_id("alice@example.com"), user_id("bob@example.com")
    alice_doc = make_world(alice_id, "ALICE-DOC")
    bob_doc = make_world(bob_id, "BOB-DOC")
    wired.provider._script.extend(
        [completed("A says [1] and [2].", USAGE), completed("B says [1].", USAGE)]
    )
    a = ask(api, alice).json()
    b = ask(api, bob).json()

    fields = (
        "ordinal, marker, document_id, chunk_index, start_offset, end_offset,"
        " page_start, page_end, span_sha256, source_version, source_sha256"
    )
    for body, owner, document in ((a, alice_id, alice_doc), (b, bob_id, bob_doc)):
        assistant = body["assistant_message"]
        stored = rows(
            f"SELECT {fields} FROM message_citations WHERE message_id = :m"
            " ORDER BY ordinal",
            m=assistant["id"],
        )
        assert stored  # the answer really cited something
        assert [
            tuple(c[k] for k in fields.split(", ")) for c in assistant["citations"]
        ] == [tuple(r) for r in stored]
        assert {r[2] for r in stored} == {document}
        # the message is the assistant's, in this response's conversation, owned by the asker
        assert rows(
            "SELECT m.role, m.conversation_id, c.owner_id FROM messages m"
            " JOIN conversations c ON c.id = m.conversation_id WHERE m.id = :m",
            m=assistant["id"],
        ) == [("assistant", body["conversation_id"], owner)]
        # the user message carries no citation
        assert body["user_message"]["citations"] == []
        assert rows(
            "SELECT count(*) FROM message_citations WHERE message_id = :m",
            m=body["user_message"]["id"],
        ) == [(0,)]

    # no citation row hangs on any message outside the two assistant messages
    owners = rows(
        "SELECT mc.message_id FROM message_citations mc ORDER BY mc.message_id"
    )
    assert owners == sorted(
        [(a["assistant_message"]["id"],) for _ in a["assistant_message"]["citations"]]
        + [(b["assistant_message"]["id"],) for _ in b["assistant_message"]["citations"]]
    )
