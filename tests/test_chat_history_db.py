"""CP4.3: conversation history end to end through POST /api/v1/ask, on real rows.

Runs against documind_test (the normal conftest). The real application, pipeline, retrieval,
ownership query, history loader, publication and citation storage. As in test_chat_api.py, only
the embedding model, the Groq provider and the readiness check are replaced; the history
activation lock is opened for each test that needs it. Nothing here shows how a real model
uses the history. The loader's own selection rules are tests/test_chat_history.py.
"""

import logging

import pytest
from pydantic import SecretStr
from sqlalchemy import text

from app.api import chat_deps
from app.api.chat_errors import NOT_FOUND, map_error_code
from app.core import chat_config
from app.core.chat_config import ChatSettings
from app.rag import chat_error_codes as codes
from app.rag import chat_history
from app.rag.chat_history_prompt import HISTORY_HEADER
from app.rag.chat_prompt import HISTORY_SYSTEM_RULE
from app.rag.chat_provider import completed, unusable
from tests import test_chat_api as api_tests
from tests.chat_invariants import assert_every_request_valid
from tests.chat_pipeline_db import attempt_history, execute, rows
from tests.test_chat_history import recorded_sql

# The fixtures of the POST /ask tests, reused as they are.
wired = api_tests.wired
api = api_tests.api
alice = api_tests.alice

USAGE = api_tests.USAGE
FIRST = "FIRST-QUESTION about the chunks?"
FOLLOW_UP = "FOLLOW-UP what about the last one?"


# ---------------------------------------------------------------- fixtures and helpers


def enable(monkeypatch):
    """History on, for this test only: the build's activation lock stays closed."""
    monkeypatch.setattr(chat_config, "HISTORY_ACTIVATION_APPROVED", True)
    settings = ChatSettings(
        groq_api_key=SecretStr("not-a-real-key"),
        daily_token_limit=10_000_000,
        model="m",
        history_enabled=True,
    )
    monkeypatch.setattr(chat_deps, "get_ready_chat_settings", lambda: settings)


@pytest.fixture
def history(wired, monkeypatch):
    enable(monkeypatch)
    return wired


@pytest.fixture
def loads(monkeypatch):
    """Records each real history load: the owner, and the state it was read in."""
    seen = []
    real = chat_history.load_recent_turns

    def spy(db, *, owner_id, conversation_id, **kwargs):
        seen.append(
            (
                owner_id,
                conversation_id,
                db.in_transaction(),
                api_tests.count("messages"),
            )
        )
        return real(db, owner_id=owner_id, conversation_id=conversation_id, **kwargs)

    monkeypatch.setattr(chat_history, "load_recent_turns", spy)
    return seen


def say(wired, api, headers, question, key, reply=api_tests.ANSWER, **body):
    """Ask and answer. Returns (response body, the (system, user) the provider got)."""
    response = api_tests.answered(
        wired,
        api,
        headers,
        script=[completed(reply, USAGE)],
        question=question,
        key=key,
        **body,
    )
    assert response.json()["status"] == "answered", response.text
    return response.json(), wired.provider.calls[-1]


def history_part(call, base):
    """The history block of ``call``, which must otherwise be exactly the ``base`` prompt."""
    system, user = call
    assert system == base[0] + HISTORY_SYSTEM_RULE
    assert user.startswith(HISTORY_HEADER) and user.endswith("\n" + base[1])
    return user[: -len(base[1])]


def citation_rows(message_id):
    return [
        tuple(r)
        for r in rows(
            "SELECT ordinal, document_id, chunk_index, span_sha256 FROM message_citations"
            " WHERE message_id = :m ORDER BY ordinal",
            m=message_id,
        )
    ]


def seed_turn(conversation, question, answer, seq=1):
    api_tests.add_message(conversation, seq, "user", question)
    api_tests.add_message(conversation, seq + 1, "assistant", answer)


# ---------------------------------------------------------------- context and provenance


def test_a_follow_up_gets_only_this_conversation_and_cites_only_current_sources(
    api, history, auth_headers, alice, make_user
):
    document = api_tests.make_world(alice)
    make_user("bob@example.com")
    bob = api_tests.user_id("bob@example.com")
    bob_document = api_tests.make_world(bob)
    execute(  # same length as the seeded text: the table checks it against the offsets
        "UPDATE document_chunks SET text = 'BOB-SECRET-DOC' WHERE document_id = :d",
        d=bob_document,
    )
    seed_turn(
        api_tests.add_conversation(bob), "BOB-SECRET question", "BOB-SECRET reply"
    )
    seed_turn(
        api_tests.add_conversation(alice), "OTHER-CHAT question", "OTHER-CHAT reply"
    )
    # The follow-up as a new conversation: the prompt with no history to add.
    _, base = say(history, api, auth_headers, FOLLOW_UP, "k-base")
    first, _ = say(history, api, auth_headers, FIRST, "k-1")
    conversation = first["conversation_id"]
    before = citation_rows(first["assistant_message"]["id"])

    second, call = say(
        history,
        api,
        auth_headers,
        FOLLOW_UP,
        "k-2",
        reply="Only the last one [3].",
        conversation_id=conversation,
    )

    block = history_part(call, base)
    assert FIRST in block
    assert "It says so (1) and also (2)." in block
    assert FOLLOW_UP not in block and call[1].count(FOLLOW_UP) == 1
    assert "BOB-SECRET" not in call[1] and "OTHER-CHAT" not in call[1]
    cited = citation_rows(second["assistant_message"]["id"])
    assert [(r[0], r[1], r[2]) for r in cited] == [(1, document, 2)]
    assert [(r[0], r[1], r[2]) for r in before] == [(1, document, 0), (2, document, 1)]
    assert citation_rows(first["assistant_message"]["id"]) == before
    assert second["assistant_message"]["content"] == "Only the last one [3]."
    assert_every_request_valid()


def test_only_the_latest_three_completed_turns_are_sent_oldest_first(
    api, history, auth_headers, alice
):
    api_tests.make_world(alice)
    _, base = say(history, api, auth_headers, FOLLOW_UP, "k-base")
    first, _ = say(
        history, api, auth_headers, "QUESTION-1", "k-1", reply="REPLY-1 [1]."
    )
    conversation = first["conversation_id"]
    for n in (2, 3, 4):
        say(
            history,
            api,
            auth_headers,
            f"QUESTION-{n}",
            f"k-{n}",
            reply=f"REPLY-{n} [1].",
            conversation_id=conversation,
        )
    history.provider._script.append(unusable())  # a request that completes no turn
    failed = api_tests.ask(
        api,
        auth_headers,
        key="k-failed",
        question="FAILED-QUESTION",
        conversation_id=conversation,
    )
    assert failed.status_code == map_error_code(codes.INVALID_RESPONSE).status_code

    _, call = say(
        history, api, auth_headers, FOLLOW_UP, "k-5", conversation_id=conversation
    )

    block = history_part(call, base)
    expected = [f"{kind}-{n}" for n in (2, 3, 4) for kind in ("QUESTION", "REPLY")]
    positions = [block.index(word) for word in expected]
    assert positions == sorted(positions)
    assert "QUESTION-1" not in block and "REPLY-1" not in block
    assert "FAILED-QUESTION" not in call[1]
    assert_every_request_valid()


def test_history_is_read_before_this_request_is_stored_and_never_on_a_replay(
    api, history, auth_headers, alice, loads
):
    api_tests.make_world(alice)
    first, call = say(history, api, auth_headers, FIRST, "k-1")
    assert loads == []  # a new conversation has no history to read
    assert HISTORY_HEADER not in call[1] and HISTORY_SYSTEM_RULE not in call[0]
    conversation = first["conversation_id"]

    second, _ = say(
        history, api, auth_headers, FOLLOW_UP, "k-2", conversation_id=conversation
    )
    replay = api_tests.ask(
        api, auth_headers, key="k-2", question=FOLLOW_UP, conversation_id=conversation
    )

    # Read once, in a transaction of its own, while only the first turn was stored.
    assert loads == [(alice, conversation, True, 2)]
    assert replay.json()["replayed"] is True
    assert replay.json()["assistant_message"] == second["assistant_message"]
    assert len(history.provider.calls) == 2
    assert api_tests.count("messages") == 4


# ---------------------------------------------------------------- ownership


def test_a_foreign_conversation_is_a_404_and_its_history_is_never_read(
    api, history, auth_headers, alice, make_user, loads
):
    api_tests.make_world(alice)
    make_user("bob@example.com")
    foreign = api_tests.add_conversation(api_tests.user_id("bob@example.com"))
    seed_turn(foreign, "BOB-SECRET question", "BOB-SECRET reply")

    response = api_tests.ask(api, auth_headers, conversation_id=foreign)

    assert (response.status_code, response.json()) == (
        404,
        {"detail": NOT_FOUND.detail},
    )
    assert loads == [] and history.provider.calls == []


def test_the_reader_itself_returns_nothing_for_another_owner(
    db, monkeypatch, alice, make_user, caplog
):
    enable(monkeypatch)
    make_user("bob@example.com")
    bob = api_tests.user_id("bob@example.com")
    conversation = api_tests.add_conversation(alice)
    seed_turn(conversation, FIRST, "ALICE-ONLY reply")
    context = chat_deps.AskContext(alice, FOLLOW_UP, conversation)
    read = chat_deps.request_history(context, chat_deps.get_ready_chat_settings())

    assert FIRST in read(db, owner_id=alice, token_budget=600)
    assert read(db, owner_id=bob, token_budget=600) == ""
    assert "chat history unavailable" not in caplog.text  # empty, not a failed read
    assert not db.in_transaction()


# ---------------------------------------------------------------- failures


def stored(conversation):
    return [
        tuple(r)
        for r in rows(
            "SELECT seq, role, content FROM messages WHERE conversation_id = :c"
            " ORDER BY seq",
            c=conversation,
        )
    ]


def attempts_of(key):
    [request_id] = [
        r[0]
        for r in rows("SELECT id FROM chat_requests WHERE idempotency_key = :k", k=key)
    ]
    return [a.status for a in attempt_history(request_id)]


def test_a_database_error_reading_history_is_rolled_back_before_the_answer_is_stored(
    api, history, auth_headers, alice, monkeypatch, caplog
):
    api_tests.make_world(alice)
    _, base = say(history, api, auth_headers, FOLLOW_UP, "k-base")
    conversation = api_tests.add_conversation(alice)
    seed_turn(conversation, "SECRET-EARLIER question", "SECRET-EARLIER reply")
    in_transaction = []

    def broken(db, **kwargs):
        in_transaction.append(db.in_transaction())
        db.execute(text("SELECT 1 / 0"))  # PostgreSQL aborts the transaction

    with monkeypatch.context() as patch:
        patch.setattr(chat_history, "load_recent_turns", broken)
        with recorded_sql() as log, caplog.at_level(logging.WARNING):
            body, call = say(
                history,
                api,
                auth_headers,
                FOLLOW_UP,
                "k-1",
                conversation_id=conversation,
            )

    assert in_transaction == [True]
    failed = log.index("SELECT 1 / 0")
    assert log[failed + 1] == "ROLLBACK"  # nothing else runs in the aborted transaction
    assert "COMMIT" in log[failed + 2 :]
    assert f"conversation_id={conversation} error=DataError" in caplog.text
    assert "SECRET-EARLIER" not in caplog.text
    assert call == base
    assert body["conversation_id"] == conversation
    assert stored(conversation)[2:] == [
        (3, "user", FOLLOW_UP),
        (4, "assistant", api_tests.ANSWER),
    ]
    assert attempts_of("k-1") == ["succeeded"]

    # The next request, with the real loader again, reads both turns and is stored too.
    _, call = say(
        history, api, auth_headers, "NEXT-QUESTION", "k-2", conversation_id=conversation
    )
    user_message = call[1]
    assert user_message.startswith(HISTORY_HEADER)
    assert "SECRET-EARLIER question" in user_message and FOLLOW_UP in user_message
    assert len(stored(conversation)) == 6
    assert attempts_of("k-2") == ["succeeded"]
    assert_every_request_valid()


def test_a_question_without_an_answer_is_an_integrity_error_and_is_left_out(
    api, history, auth_headers, alice, caplog
):
    api_tests.make_world(alice)
    _, base = say(history, api, auth_headers, FOLLOW_UP, "k-base")
    conversation = api_tests.add_conversation(alice)
    # The schema allows this; publication never writes it. The loader rejects an odd number
    # of messages as "incomplete" (tests/test_chat_history.py, case "lone-user").
    api_tests.add_message(conversation, 1, "user", "SECRET-UNANSWERED question")

    with caplog.at_level(logging.WARNING):
        _, call = say(
            history,
            api,
            auth_headers,
            FOLLOW_UP,
            "k-1",
            conversation_id=conversation,
        )

    assert f"conversation_id={conversation} error=HistoryIntegrityError" in caplog.text
    assert "SECRET-UNANSWERED" not in caplog.text
    assert call == base
    assert stored(conversation) == [
        (1, "user", "SECRET-UNANSWERED question"),
        (2, "user", FOLLOW_UP),
        (3, "assistant", api_tests.ANSWER),
    ]
    assert attempts_of("k-1") == ["succeeded"]
    assert_every_request_valid()


# ---------------------------------------------------------------- disabled


def test_disabled_history_leaves_the_prompt_and_citations_unchanged(
    api, wired, auth_headers, alice, loads
):
    document = api_tests.make_world(alice)
    _, base = say(wired, api, auth_headers, FOLLOW_UP, "k-base")
    first, _ = say(wired, api, auth_headers, FIRST, "k-1")

    second, call = say(
        wired,
        api,
        auth_headers,
        FOLLOW_UP,
        "k-2",
        conversation_id=first["conversation_id"],
    )

    assert call == base and loads == []
    cited = citation_rows(second["assistant_message"]["id"])
    assert [(r[0], r[1], r[2]) for r in cited] == [(1, document, 0), (2, document, 1)]
    assert_every_request_valid()
