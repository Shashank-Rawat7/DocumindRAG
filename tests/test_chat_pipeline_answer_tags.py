"""CP5 step 5: tagged answers through the pipeline, with every database service replaced.

Run with ``--noconftest``: no database, network or model. The prompt builder, parser, citation
resolution and attribution are the real ones. What is actually written to PostgreSQL is covered
by ``test_chat_answer_tags_persistence.py``.
"""

from __future__ import annotations

import contextlib
import hashlib
import logging
from types import SimpleNamespace

import pytest
from pydantic import SecretStr

from app.core import chat_config
from app.core.chat_config import ChatSettings
from app.rag import chat_error_codes as codes
from app.rag import chat_pipeline as pipeline
from app.rag.chat_answer_tags import (
    ENVELOPE_FAILURES,
    AnswerSource,
    AttributionIssue,
    parse_tagged_answer,
)
from app.rag.chat_attempt_lifecycle import TransitionOutcome
from app.rag.chat_attempt_start import AttemptStartOutcome
from app.rag.chat_prompt import SYSTEM_PROMPT_V1, SYSTEM_PROMPT_V3, build_prompt
from app.rag.chat_provider import ProviderResult, ProviderResultKind, ProviderUsage
from app.rag.chat_request_finalization import (
    FailAfterGenerationOutcome,
    PublishOutcome,
)
from app.rag.retrieval import RetrievedChunk
from tests.chat_fakes import ScriptedProvider

QUESTION = "What does chunk number 0 say?"
USAGE = ProviderUsage(prompt_tokens=50, completion_tokens=20)
SECRET = "BODY-THAT-MUST-NOT-BE-LOGGED"


def chunk(index):
    text = f"chunk number {index}"
    return RetrievedChunk(
        chunk_id=100 + index,
        document_id=7,
        chunk_index=index,
        start_offset=index * 100,
        end_offset=index * 100 + len(text),
        page_start=None,
        page_end=None,
        text=text,
        span_sha256=hashlib.sha256(text.encode()).hexdigest(),
        score=0.9,
        source_version=1,
        source_sha256="b" * 64,
    )


CHUNKS = (chunk(0), chunk(1))


def envelope(body, label="documents"):
    return f"<<<ANSWER {label}>>>\n{body}\n<<<END ANSWER>>>"


class FakeDb:
    def __init__(self):
        self.open = False

    def in_transaction(self):
        return self.open

    @contextlib.contextmanager
    def begin(self):
        self.open = True
        try:
            yield
        finally:
            self.open = False

    def rollback(self):
        self.open = False


class Services:
    """The pipeline's database services, replaced by recorders."""

    def __init__(self, monkeypatch):
        self.published = []
        self.failed = []
        self.failed_usage = []
        self.reserved = []
        self.recovery = pipeline.RecoveryResult(pipeline.RecoveryOutcome.PROCEED)
        for name in (
            "recover_request",
            "retrieve_chunks",
            "start_attempt",
            "mark_llm_started",
            "publish_success",
            "fail_request_after_generation",
        ):
            monkeypatch.setattr(pipeline, name, getattr(self, name))

    def recover_request(self, db, owner_id, request_id):
        return self.recovery

    def retrieve_chunks(self, db, **kwargs):
        return CHUNKS

    def start_attempt(self, db, owner_id, request_id, **kwargs):
        self.reserved.append(kwargs["reserved_tokens"])
        return SimpleNamespace(outcome=AttemptStartOutcome.STARTED, attempt_id=11)

    def mark_llm_started(self, db, attempt_id):
        return TransitionOutcome.APPLIED

    def publish_success(self, db, owner_id, request_id, attempt_id, **kwargs):
        self.published.append(kwargs)
        return SimpleNamespace(outcome=PublishOutcome.PUBLISHED)

    def fail_request_after_generation(
        self, db, owner_id, request_id, attempt_id, code, *usage
    ):
        self.failed.append(code)
        self.failed_usage.append(usage)
        return SimpleNamespace(outcome=FailAfterGenerationOutcome.FAILED)


@pytest.fixture
def services(monkeypatch):
    return Services(monkeypatch)


def settings(monkeypatch, tags):
    if tags:
        monkeypatch.setattr(chat_config, "ANSWER_TAGS_ACTIVATION_APPROVED", True)
    return ChatSettings(SecretStr("k"), 10_000_000, "m", answer_tags_enabled=tags)


def run(monkeypatch, reply, tags=True):
    provider = ScriptedProvider(
        [ProviderResult(ProviderResultKind.COMPLETED, content=reply, usage=USAGE)]
    )
    result = pipeline.run_chat_pipeline(
        FakeDb(),
        owner_id=1,
        request_id=2,
        question=QUESTION,
        provider=provider,
        settings=settings(monkeypatch, tags),
        embedder=SimpleNamespace(embedding_id="emb", embed_query=lambda text: [0.0]),
        sleep=lambda seconds: None,
    )
    return result, provider


def stored(services):
    """(text, source, issue, cited markers) of the one published answer."""
    [call] = services.published
    attribution = call["attribution"]
    return (
        call["assistant_content"],
        attribution.answer_source,
        attribution.attribution_issue,
        [citation.marker for citation in call["citations"]],
    )


D, K, U = AnswerSource.DOCUMENTS, AnswerSource.UNKNOWN, AnswerSource.UNLABELLED
I = AttributionIssue


# ---------- flag off ----------


def test_off_by_default_nothing_changes(monkeypatch, services):
    def forbidden(*args, **kwargs):
        raise AssertionError("tags are off")

    monkeypatch.setattr(pipeline, "parse_tagged_answer", forbidden)
    monkeypatch.setattr(pipeline, "attribute_answer", forbidden)
    reply = envelope("Body [1].")
    result, provider = run(monkeypatch, reply, tags=False)
    assert result.outcome is pipeline.PipelineOutcome.ANSWERED
    expected = build_prompt(QUESTION, CHUNKS)
    assert provider.calls == [(expected.system_message, expected.user_message)]
    assert expected.system_message == SYSTEM_PROMPT_V1
    assert services.reserved == [expected.reservation_tokens]
    [call] = services.published
    assert call["assistant_content"] == reply  # raw, exactly as generated
    assert "attribution" not in call


# ---------- flag on ----------


def test_on_uses_prompt_v3_and_reserves_for_it(monkeypatch, services):
    _, provider = run(monkeypatch, envelope("Body [1]."))
    expected = build_prompt(QUESTION, CHUNKS, prompt_version="v3")
    assert provider.calls == [(SYSTEM_PROMPT_V3, expected.user_message)]
    assert services.reserved == [expected.reservation_tokens]
    assert (
        expected.reservation_tokens > build_prompt(QUESTION, CHUNKS).reservation_tokens
    )


@pytest.mark.parametrize(
    ("reply", "text", "source", "issue", "markers"),
    [
        (envelope("Body [1]."), "Body [1].", D, None, [1]),
        (envelope("Body [2].").replace("\n", "\r\n"), "Body [2].", D, None, [2]),
        (envelope("Not covered.", "unknown"), "Not covered.", K, None, []),
        # invalid markers downgrade; the valid citation is still saved, the invalid one never
        (envelope("A [1]. B [9]."), "A [1]. B [9].", U, I.INVALID_CITATION, [1]),
        (envelope("No marker."), "No marker.", U, I.NO_CITATION, []),
        (envelope("See [1].", "unknown"), "See [1].", U, I.UNEXPECTED_CITATION, [1]),
        # general is ineligible: never stored as general, never turned into unknown
        (envelope("Paris.", "general"), "Paris.", U, I.SOURCE_NOT_ELIGIBLE, []),
        (envelope("From [1].", "general"), "From [1].", U, I.SOURCE_NOT_ELIGIBLE, [1]),
        # the body, not the tags, decides what is code
        (envelope("    [1]\n[2]"), "    [1]\n[2]", D, None, [2]),
    ],
)
def test_what_is_published(monkeypatch, services, reply, text, source, issue, markers):
    result, _ = run(monkeypatch, reply)
    assert result.outcome is pipeline.PipelineOutcome.ANSWERED
    assert stored(services) == (text, source, issue, markers)
    assert services.published[0]["attribution"].answer_format == "tags-v1"
    assert services.published[0]["prompt_tokens"] == 50
    assert services.failed == []


@pytest.mark.parametrize(
    "reply",
    [
        envelope("   "),
        envelope("[9]"),  # marker-only body: the same rule as without tags
    ],
)
def test_the_existing_publishability_rules_apply_to_the_parsed_text(
    monkeypatch, services, reply
):
    result, _ = run(monkeypatch, reply)
    assert (result.outcome, result.error_code) == (
        pipeline.PipelineOutcome.FAILED,
        codes.INVALID_RESPONSE,
    )
    assert services.published == [] and services.failed == [codes.INVALID_RESPONSE]


# No sound envelope: nothing of the reply is published (the parser itself is unchanged).
BROKEN = [
    ("Plain [2].", I.MISSING_ENVELOPE),
    ("<<<answer documents>>>\nA [1].\n<<<end answer>>>", I.MISSING_ENVELOPE),
    ("**<<<ANSWER documents>>>**\nA [1].", I.MISSING_ENVELOPE),
    ("<<<ANSWER documents>>>\n[9]", I.UNCLOSED_ENVELOPE),
    ("<<<ANSWER documents>>>", I.UNCLOSED_ENVELOPE),
    ("[9]\n<<<END ANSWER>>>", I.MALFORMED_TAG),
    (envelope("A [1].") + "\n<<<END ANSWER>>>", I.DUPLICATE_TAG),
    ("Sure.\n" + envelope("A [1]."), I.TEXT_OUTSIDE_ENVELOPE),
    (envelope("Hm.", "web"), I.UNKNOWN_TAG),
    (envelope(""), I.EMPTY_BODY),
]


def test_every_parser_issue_fails_closed_and_no_claim_issue_does():
    claim_issues = {
        I.SOURCE_NOT_ELIGIBLE,
        I.INVALID_CITATION,
        I.NO_CITATION,
        I.UNEXPECTED_CITATION,
    }
    assert ENVELOPE_FAILURES == set(I) - claim_issues
    assert {issue for _, issue in BROKEN} == ENVELOPE_FAILURES


@pytest.mark.parametrize(("reply", "issue"), BROKEN)
def test_a_broken_envelope_publishes_nothing(
    monkeypatch, services, caplog, reply, issue
):
    caplog.set_level(logging.INFO, logger="documind")
    assert parse_tagged_answer(reply).issue is issue
    result, provider = run(monkeypatch, reply)
    assert (result.outcome, result.error_code) == (
        pipeline.PipelineOutcome.FAILED,
        codes.INVALID_RESPONSE,
    )
    assert services.published == [] and services.failed == [codes.INVALID_RESPONSE]
    # charged like any other unusable reply: the reported usage, one provider call
    assert services.failed_usage == [(USAGE.prompt_tokens, USAGE.completion_tokens)]
    assert len(provider.calls) == 1
    messages = [r.getMessage() for r in caplog.records]
    assert f"chat pipeline request_id=2 envelope_issue={issue.value}" in messages


@pytest.mark.parametrize("reply", ["Plain [2].", "<<<ANSWER documents>>>\nA [1]."])
def test_without_tags_the_same_reply_is_still_published_raw(
    monkeypatch, services, reply
):
    result, _ = run(monkeypatch, reply, tags=False)
    assert result.outcome is pipeline.PipelineOutcome.ANSWERED
    assert services.published[0]["assistant_content"] == reply


def test_a_parser_failure_is_an_internal_error(monkeypatch, services):
    def broken(raw):
        raise RuntimeError("boom")

    monkeypatch.setattr(pipeline, "parse_tagged_answer", broken)
    result, _ = run(monkeypatch, envelope("Body [1]."))
    assert result.error_code == codes.INTERNAL_ERROR and services.published == []


def test_a_replay_parses_nothing_and_calls_no_provider(monkeypatch, services):
    def forbidden(*args, **kwargs):
        raise AssertionError("a replay must not parse")

    monkeypatch.setattr(pipeline, "parse_tagged_answer", forbidden)
    services.recovery = pipeline.RecoveryResult(
        pipeline.RecoveryOutcome.REPLAY_SUCCEEDED, request=SimpleNamespace()
    )
    result, provider = run(monkeypatch, "unused")
    assert result.outcome is pipeline.PipelineOutcome.REPLAYED_SUCCESS
    assert provider.calls == [] and services.published == []


def test_the_log_names_codes_and_never_the_answer(monkeypatch, services, caplog):
    caplog.set_level(logging.INFO, logger="documind")
    run(monkeypatch, envelope(f"{SECRET} [9]"))
    messages = [r.getMessage() for r in caplog.records]
    assert (
        "chat pipeline request_id=2 answer_source=unlabelled "
        "attribution_issue=invalid_citation"
    ) in messages
    assert not any(SECRET in m for m in messages)
