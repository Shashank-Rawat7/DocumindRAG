"""CP2: hybrid answers end to end through POST /api/v1/ask, on real rows.

Runs against documind_test (the normal conftest), with the same replacements as
test_chat_general_answers_db.py: the embedding model, the Groq provider and the readiness check.
The replies are scripted, so nothing here shows how a real model follows the hybrid prompt.
"""

import pytest
from pydantic import SecretStr

from app.api import chat_deps
from app.core.chat_config import ChatSettings
from app.rag.chat_prompt import (
    GENERAL_SYSTEM_PROMPT,
    HISTORY_SYSTEM_RULE,
    HYBRID_GENERAL_HEADING,
    HYBRID_SYSTEM_PROMPT,
)
from tests import test_chat_api as api_tests
from tests.chat_invariants import assert_every_request_valid
from tests.document_factory import insert_document
from tests.test_chat_general_answers_db import (
    GENERAL,
    NOT_RETRIEVABLE,
    REPLY,
    answer,
    count,
)
from tests.test_documents_searchable import add_chunk, set_state

wired = api_tests.wired
api = api_tests.api
alice = api_tests.alice

MIXED = f"It says chunk number 0 [1].\\n{HYBRID_GENERAL_HEADING}\\nA chunk is a piece of text."


@pytest.fixture
def hybrid(wired, monkeypatch):
    """History, general and hybrid answers on, as in the intended deployment."""
    settings = ChatSettings(
        groq_api_key=SecretStr("not-a-real-key"),
        daily_token_limit=10_000_000,
        model="m",
        general_answers_enabled=True,
        history_enabled=True,
        hybrid_answers_enabled=True,
    )
    monkeypatch.setattr(chat_deps, "get_ready_chat_settings", lambda: settings)
    return wired


@pytest.mark.parametrize("name", list(NOT_RETRIEVABLE))
def test_a_document_that_cannot_be_searched_does_not_block_the_general_answer(
    api, hybrid, auth_headers, alice, name
):
    columns, with_chunk = NOT_RETRIEVABLE[name]
    document_id = insert_document(auth_headers)
    if columns:
        set_state(document_id, **columns)
    if with_chunk:
        add_chunk(document_id)

    body = answer(hybrid, api, auth_headers)

    assert [call[0] for call in hybrid.provider.calls] == [GENERAL_SYSTEM_PROMPT]
    assert body["assistant_message"]["attribution"] == GENERAL
    assert body["assistant_message"]["citations"] == []
    assert_every_request_valid()


def test_a_general_question_with_searchable_documents_cites_nothing(
    api, hybrid, auth_headers, alice
):
    api_tests.make_world(alice)
    reply = f"The sources do not cover this.\\n{HYBRID_GENERAL_HEADING}\\n{REPLY}"

    body = answer(hybrid, api, auth_headers, reply=reply)

    assert [call[0] for call in hybrid.provider.calls] == [HYBRID_SYSTEM_PROMPT]
    assert body["assistant_message"]["content"] == reply
    assert body["assistant_message"]["citations"] == []
    assert body["assistant_message"]["attribution"] is None
    assert count("message_citations") == 0
    assert_every_request_valid()


def test_a_mixed_answer_keeps_its_citation_and_the_follow_up_gets_history(
    api, hybrid, auth_headers, alice
):
    api_tests.make_world(alice)

    first = answer(hybrid, api, auth_headers, reply=MIXED)
    assert [c["marker"] for c in first["assistant_message"]["citations"]] == [1]
    answer(
        hybrid,
        api,
        auth_headers,
        reply=MIXED,
        key="key-2",
        question="Explain that further.",
        conversation_id=first["conversation_id"],
    )

    [_, (system_message, user_message)] = hybrid.provider.calls
    assert system_message == HYBRID_SYSTEM_PROMPT + HISTORY_SYSTEM_RULE
    assert "A chunk is a piece of text." in user_message
    assert "chunk number 0 (1)" in user_message  # the old marker is not a citation
    assert "Explain that further." in user_message
    assert count("message_citations") == 2
    assert_every_request_valid()
