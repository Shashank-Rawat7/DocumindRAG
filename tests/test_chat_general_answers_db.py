"""CP3: general answers end to end through POST /api/v1/ask, on real rows.

Runs against documind_test (the normal conftest). The real application, pipeline, retrieval,
ownership query, publication and history. As in test_chat_api.py, only the embedding model, the
Groq provider and the readiness check are replaced; the activation lock is opened for each test
that needs it. Nothing here shows how a real model follows the general prompt.
"""

import pytest
from pydantic import SecretStr
from sqlalchemy import text

from app.api import chat_deps
from app.core import chat_config
from app.core.chat_config import ChatSettings
from app.core.database import engine
from app.rag import chat_error_codes as codes
from app.rag.chat_prompt import GENERAL_SYSTEM_PROMPT, build_general_prompt
from app.rag.chat_provider import completed
from tests import test_chat_api as api_tests
from tests.chat_invariants import assert_every_request_valid
from tests.chat_pipeline_db import attempt_history, rows, snapshot
from tests.document_factory import insert_document
from tests.test_documents_searchable import PUBLICATION, add_chunk, set_state

# The fixtures of the POST /ask tests, reused as they are.
wired = api_tests.wired
api = api_tests.api
alice = api_tests.alice

QUESTION = api_tests.QUESTION
USAGE = api_tests.USAGE
NO_ANSWER = api_tests.NO_ANSWER_DETAIL
CHARGED = USAGE.prompt_tokens + USAGE.completion_tokens
REPLY = "A heap is a tree-shaped priority queue."
GENERAL = {"source": "general", "issue": None}

# ``api_tests.FakeEmbedder`` embeds with the id "emb": a publication by "emb" is searchable,
# one under any other id is not.
PUBLISHED = {**PUBLICATION, "indexed_embedding_id": "emb"}


@pytest.fixture
def general(wired, monkeypatch):
    """General answers on, for this test only: the build's activation lock stays closed."""
    monkeypatch.setattr(chat_config, "GENERAL_ANSWERS_ACTIVATION_APPROVED", True)
    settings = ChatSettings(
        groq_api_key=SecretStr("not-a-real-key"),
        daily_token_limit=10_000_000,
        model="m",
        general_answers_enabled=True,
    )
    monkeypatch.setattr(chat_deps, "get_ready_chat_settings", lambda: settings)
    return wired


def answer(wired, api, headers, reply=REPLY, **body):
    wired.provider._script.append(completed(reply, USAGE))
    response = api_tests.ask(api, headers, **body)
    assert response.status_code == 200, response.text
    assert response.json()["status"] == "answered", response.text
    return response.json()


def no_answer(api, headers, **body):
    response = api_tests.ask(api, headers, **body)
    assert response.status_code == 200, response.text
    assert response.json()["status"] == "no_answer", response.text
    assert response.json()["detail"] == NO_ANSWER
    return response.json()


def stored_messages():
    return [
        tuple(r)
        for r in rows(
            "SELECT role, content, answer_source, answer_format, attribution_issue"
            " FROM messages ORDER BY conversation_id, seq"
        )
    ]


def stored_requests():
    return [
        tuple(r)
        for r in rows("SELECT status, error_code FROM chat_requests ORDER BY id")
    ]


def history(api, headers, conversation_id):
    return api.get(f"/api/v1/conversations/{conversation_id}/messages", headers=headers)


def count(table):
    return api_tests.count(table)


def delete_document(document_id):
    """Delete this one document (and its chunks, by cascade); it must have existed."""
    with engine.begin() as connection:
        result = connection.execute(
            text("DELETE FROM documents WHERE id = :document_id"),
            {"document_id": document_id},
        )
    assert result.rowcount == 1


# ---------------------------------------------------------------- persistence and attribution


def test_an_owner_without_documents_gets_a_stored_general_answer(
    api, general, auth_headers, alice
):
    body = answer(general, api, auth_headers)

    prompt = build_general_prompt(QUESTION)
    assert general.provider.calls == [(prompt.system_message, prompt.user_message)]
    user, assistant = body["user_message"], body["assistant_message"]
    assert user["attribution"] is None and user["content"] == QUESTION
    assert assistant["attribution"] == GENERAL
    assert assistant["content"] == REPLY and assistant["citations"] == []
    assert stored_messages() == [
        ("user", QUESTION, None, None, None),
        ("assistant", REPLY, "general", "server-v1", None),
    ]
    assert count("message_citations") == 0
    assert stored_requests() == [("succeeded", None)]
    [request_id] = [r[0] for r in rows("SELECT id FROM chat_requests")]
    [attempt] = attempt_history(request_id)
    assert (attempt.status, attempt.charged_tokens) == ("succeeded", CHARGED)
    stored = history(api, auth_headers, body["conversation_id"])
    assert stored.status_code == 200
    assert stored.json() == [user, assistant]
    assert_every_request_valid()


def test_a_second_general_answer_continues_the_conversation(
    api, general, auth_headers, alice
):
    first = answer(general, api, auth_headers)
    second = answer(
        general,
        api,
        auth_headers,
        key="key-2",
        conversation_id=first["conversation_id"],
    )
    assert second["conversation_id"] == first["conversation_id"]
    assert second["assistant_message"]["seq"] == 4
    assert second["assistant_message"]["attribution"] == GENERAL
    assert count("conversations") == 1
    assert_every_request_valid()


# ---------------------------------------------------------------- replay


def test_a_replay_returns_the_stored_general_answer_without_regenerating(
    api, general, auth_headers, alice, monkeypatch
):
    first = answer(general, api, auth_headers)
    before = snapshot()
    # Neither a document added since nor the setting at replay time changes what is stored.
    insert_document(auth_headers)

    # 1. Replay while general answers are still enabled.
    enabled = api_tests.ask(api, auth_headers)
    assert enabled.status_code == 200, enabled.text
    assert enabled.json() == {**first, "replayed": True}
    assert snapshot() == before
    assert len(general.provider.calls) == 1

    # 2. Disable general answers, then replay again.
    monkeypatch.setattr(
        chat_deps, "get_ready_chat_settings", lambda: api_tests.SETTINGS
    )
    disabled = api_tests.ask(api, auth_headers)
    assert disabled.status_code == 200, disabled.text
    assert disabled.json() == {**first, "replayed": True}
    assert snapshot() == before
    assert len(general.provider.calls) == 1


def test_a_stored_no_context_replays_after_the_document_is_gone(
    api, general, auth_headers, alice
):
    document_id = insert_document(auth_headers)
    first = no_answer(api, auth_headers)
    delete_document(document_id)

    assert no_answer(api, auth_headers) == {**first, "replayed": True}
    assert general.provider.calls == [] and count("messages") == 0


# ---------------------------------------------------------------- any owned document blocks


# name -> (columns written after creation, add a chunk). None of these is retrievable.
NOT_RETRIEVABLE = {
    "legacy row, no extraction state": ({}, False),
    "extraction pending": ({"processing_status": "pending"}, False),
    "extraction in progress": ({"processing_status": "processing"}, False),
    "extraction failed": (
        {"processing_status": "failed", "processing_error": "Processing failed"},
        False,
    ),
    "completed, never indexed": ({"processing_status": "completed"}, False),
    "indexing pending, never published": (
        {"processing_status": "completed", "indexing_status": "pending"},
        False,
    ),
    "indexing failed, never published": (
        {
            "processing_status": "completed",
            "indexing_status": "failed",
            "indexing_error": "Indexing failed",
        },
        False,
    ),
    "stale source version": (
        {"processing_status": "completed", "source_version": 2, **PUBLISHED},
        True,
    ),
    "another embedding model": (
        {
            "processing_status": "completed",
            **PUBLISHED,
            "indexed_embedding_id": "another-model",
        },
        True,
    ),
}


def assert_blocked_until_deleted(wired, api, headers, document_id):
    """no_context while the document exists; the general answer once it does not."""
    no_answer(api, headers)
    assert wired.provider.calls == []
    assert stored_requests() == [("failed", codes.NO_CONTEXT)]
    assert (count("chat_request_attempts"), count("messages")) == (0, 0)
    assert count("conversations") == 0

    # The control: the same owner and question, with only that document removed.
    delete_document(document_id)
    body = answer(wired, api, headers, key="key-2")
    assert body["assistant_message"]["attribution"] == GENERAL
    assert [call[0] for call in wired.provider.calls] == [GENERAL_SYSTEM_PROMPT]
    assert_every_request_valid()


@pytest.mark.parametrize("name", list(NOT_RETRIEVABLE))
def test_a_document_that_cannot_be_searched_blocks_the_general_answer(
    api, general, auth_headers, alice, name
):
    columns, with_chunk = NOT_RETRIEVABLE[name]
    document_id = insert_document(auth_headers)
    if columns:
        set_state(document_id, **columns)
    if with_chunk:
        add_chunk(document_id)

    assert_blocked_until_deleted(general, api, auth_headers, document_id)


def test_a_document_being_indexed_blocks_the_general_answer(
    api, general, auth_headers, alice
):
    document_id = insert_document(auth_headers)
    set_state(document_id, processing_status="completed")
    with engine.begin() as connection:
        connection.execute(
            text(
                "UPDATE documents SET indexing_status = 'indexing', indexing_attempt = 1, "
                "indexing_lease_expires_at = clock_timestamp() + interval '1 hour' "
                "WHERE id = :id"
            ),
            {"id": document_id},
        )

    assert_blocked_until_deleted(general, api, auth_headers, document_id)


def test_a_ready_and_a_pending_document_answer_from_the_ready_one(
    api, general, auth_headers, alice
):
    api_tests.make_world(alice)
    set_state(insert_document(auth_headers), processing_status="pending")

    body = answer(general, api, auth_headers, reply=api_tests.ANSWER)

    [(system_message, user_message)] = general.provider.calls
    assert system_message != GENERAL_SYSTEM_PROMPT
    assert "chunk number 0" in user_message
    assert body["assistant_message"]["attribution"] is None
    assert [c["marker"] for c in body["assistant_message"]["citations"]] == [1, 2]
    assert_every_request_valid()


def test_with_the_setting_off_an_owner_without_documents_gets_no_answer(
    api, wired, auth_headers, alice
):
    no_answer(api, auth_headers)
    assert wired.provider.calls == []
    assert stored_requests() == [("failed", codes.NO_CONTEXT)]


# ---------------------------------------------------------------- two users


def test_two_users_are_kept_apart_in_both_directions(
    api, general, auth_headers, alice, make_user
):
    api_tests.make_world(alice)
    bob = make_user("bob@example.com")  # no documents of his own

    # Alice's documents neither block Bob nor reach his prompt. Same key on purpose.
    bobs = answer(general, api, bob)
    prompt = build_general_prompt(QUESTION)
    assert general.provider.calls[-1] == (prompt.system_message, prompt.user_message)
    assert bobs["assistant_message"]["attribution"] == GENERAL
    assert bobs["assistant_message"]["citations"] == []

    # Alice still gets her document answer, not Bob's stored one.
    alices = answer(general, api, auth_headers, reply=api_tests.ANSWER)
    system_message, user_message = general.provider.calls[-1]
    assert system_message != GENERAL_SYSTEM_PROMPT and "chunk number 0" in user_message
    assert alices["assistant_message"]["attribution"] is None
    assert alices["conversation_id"] != bobs["conversation_id"]
    assert len(general.provider.calls) == 2

    # Neither can read the other's conversation.
    assert history(api, bob, alices["conversation_id"]).status_code == 404
    assert history(api, auth_headers, bobs["conversation_id"]).status_code == 404
    assert_every_request_valid()
