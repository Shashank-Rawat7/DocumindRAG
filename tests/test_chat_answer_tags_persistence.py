"""CP5 step 5: what a tagged answer writes to PostgreSQL. Needs documind_test (conftest)."""

from __future__ import annotations

import pytest
from pydantic import SecretStr

from app.core import chat_config
from app.core.chat_config import ChatSettings
from app.core.database import SessionLocal
from app.rag import chat_error_codes as codes
from app.rag import chat_pipeline as pipeline
from app.rag import chat_request_finalization as finalization
from app.rag.chat_answer_tags import AnswerSource, Attribution, AttributionIssue
from app.rag.chat_pipeline import PipelineOutcome
from app.rag.chat_prompt import SYSTEM_PROMPT_V1, SYSTEM_PROMPT_V3
from app.rag.chat_provider import completed
from tests.chat_fakes import ScriptedProvider
from tests.chat_invariants import assert_every_request_valid
from tests.chat_pipeline_db import (
    attempt_history,
    make_request,
    make_user,
    request_row,
    rows,
)
from tests.test_chat_pipeline import SETTINGS, USAGE, make_world, run


def envelope(body, label="documents"):
    return f"<<<ANSWER {label}>>>\n{body}\n<<<END ANSWER>>>"


@pytest.fixture
def owner():
    user = make_user("tags@example.com")
    make_world(user)
    return user


@pytest.fixture
def tags_on(monkeypatch):
    monkeypatch.setattr(chat_config, "ANSWER_TAGS_ACTIVATION_APPROVED", True)
    return ChatSettings(
        SecretStr("not-a-real-key"), 10_000_000, "m", answer_tags_enabled=True
    )


def messages():
    return [
        tuple(r)
        for r in rows(
            "SELECT role, content, answer_source, answer_format, attribution_issue"
            " FROM messages ORDER BY conversation_id, seq"
        )
    ]


def markers():
    return [r[0] for r in rows("SELECT marker FROM message_citations ORDER BY ordinal")]


def ask(owner, reply, settings=SETTINGS):
    rid = make_request(owner)
    provider = ScriptedProvider([completed(reply, USAGE)])
    return rid, provider, run(owner, rid, provider, settings=settings)


def test_flag_off_leaves_all_three_columns_null(owner):
    reply = envelope("Body [1].")
    _, provider, result = ask(owner, reply)
    assert result.outcome is PipelineOutcome.ANSWERED
    assert provider.calls[0][0] == SYSTEM_PROMPT_V1
    assert [m[1:] for m in messages()][1] == (reply, None, None, None)
    assert messages()[0][2:] == (None, None, None)
    assert_every_request_valid()


@pytest.mark.parametrize(
    ("reply", "text", "source", "issue", "cited"),
    [
        (envelope("Body [1]."), "Body [1].", "documents", None, [1]),
        (envelope("Not covered.", "unknown"), "Not covered.", "unknown", None, []),
        (
            envelope("A [2]. B [9]."),
            "A [2]. B [9].",
            "unlabelled",
            "invalid_citation",
            [2],
        ),
        (
            envelope("Paris.", "general"),
            "Paris.",
            "unlabelled",
            "source_not_eligible",
            [],
        ),
    ],
)
def test_the_answer_its_metadata_and_citations_are_stored(
    owner, tags_on, reply, text, source, issue, cited
):
    rid, provider, result = ask(owner, reply, tags_on)
    assert result.outcome is PipelineOutcome.ANSWERED
    assert provider.calls[0][0] == SYSTEM_PROMPT_V3
    user, assistant = messages()
    assert user[0] == "user" and user[2:] == (None, None, None)
    assert assistant == ("assistant", text, source, "tags-v1", issue)
    assert markers() == cited
    assert request_row(rid).status == "succeeded"
    assert_every_request_valid()


@pytest.mark.parametrize(
    "reply", ["Plain [1].", "<<<ANSWER documents>>>\n[9]", envelope("A [1].", "web")]
)
def test_a_broken_envelope_stores_a_charged_failure_that_replays(owner, tags_on, reply):
    rid, _, result = ask(owner, reply, tags_on)
    assert (result.outcome, result.error_code) == (
        PipelineOutcome.FAILED,
        codes.INVALID_RESPONSE,
    )
    assert messages() == [] and markers() == []
    stored = request_row(rid)
    assert (stored.status, stored.error_code) == ("failed", codes.INVALID_RESPONSE)
    [attempt] = attempt_history(rid)
    assert attempt.charged_tokens == USAGE.prompt_tokens + USAGE.completion_tokens
    provider = ScriptedProvider([])
    replayed = run(owner, rid, provider, settings=tags_on)
    assert replayed.outcome is PipelineOutcome.REPLAYED_FAILURE
    assert replayed.error_code == codes.INVALID_RESPONSE and provider.calls == []
    assert_every_request_valid()


def test_a_citation_failure_rolls_back_the_message_and_its_metadata(
    owner, tags_on, monkeypatch
):
    monkeypatch.setattr(finalization, "_persist_citations", lambda *args: False)
    rid, _, result = ask(owner, envelope("Body [1]."), tags_on)
    assert (result.outcome, result.error_code) == (
        PipelineOutcome.FAILED,
        codes.INVALID_RESPONSE,
    )
    assert messages() == [] and markers() == []
    assert rows("SELECT count(*) FROM conversations")[0][0] == 0
    assert request_row(rid).status == "failed"
    assert_every_request_valid()


def test_metadata_the_database_rejects_publishes_nothing(owner, tags_on, monkeypatch):
    # unlabelled without an issue breaks ck_messages_attribution_issue_consistent
    monkeypatch.setattr(
        pipeline,
        "attribute_answer",
        lambda *args, **kwargs: Attribution(AnswerSource.UNLABELLED),
    )
    rid, _, result = ask(owner, envelope("Body [1]."), tags_on)
    assert (result.outcome, result.error_code) == (
        PipelineOutcome.FAILED,
        codes.INTERNAL_ERROR,
    )
    assert messages() == [] and markers() == []
    assert request_row(rid).status == "failed"
    assert_every_request_valid()


def test_a_replay_returns_the_stored_row_without_parsing(owner, tags_on, monkeypatch):
    rid, _, _ = ask(owner, envelope("A [9] [1]."), tags_on)
    before = messages()

    def forbidden(*args, **kwargs):
        raise AssertionError("a replay must not parse")

    monkeypatch.setattr(pipeline, "parse_tagged_answer", forbidden)
    for settings in (tags_on, SETTINGS):  # the flag at replay time does not matter
        provider = ScriptedProvider([])
        result = run(owner, rid, provider, settings=settings)
        assert result.outcome is PipelineOutcome.REPLAYED_SUCCESS
        assert provider.calls == []
    assert messages() == before


def test_publish_success_refuses_anything_but_an_attribution(owner):
    with SessionLocal() as db, pytest.raises(finalization.FinalizationArgumentError):
        finalization.publish_success(
            db,
            owner,
            make_request(owner),
            1,
            user_content="q",
            assistant_content="a",
            attribution=AttributionIssue.NO_CITATION,
        )
    assert messages() == []
