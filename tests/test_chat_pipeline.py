"""C9.5b slice 2: the orchestration (chat_pipeline.run_chat_pipeline).

Runs against documind_test with a ScriptedProvider and a fake embedder. Every provider outcome
is checked against the rows it must leave behind (attempt status, charge, request status,
messages), and each test pins that exactly one settlement path ran.
"""

import ast
import contextlib
import hashlib
import inspect
import logging
import os
import subprocess
import sys
from enum import Enum
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
from pydantic import SecretStr
from sqlalchemy import create_engine, event, select
from sqlalchemy import text as sql_text
from sqlalchemy.orm import Session

import app.rag.chat_contextualization_step as step
import app.rag.chat_pipeline as pipeline
from app.api.chat_errors import map_pipeline_outcome
from app.core import chat_config
from app.core.chat_config import ChatSettings
from app.core.database import SessionLocal
from app.rag import chat_error_codes as codes
from app.rag.chat_attempt_lifecycle import TransitionOutcome
from app.rag.chat_attempt_start import AttemptStartOutcome
from app.rag.chat_contextualize import ContextStatus, Contextualization
from app.rag.chat_pipeline import (
    FailureKind,
    PipelineArgumentError,
    PipelineOutcome,
    RecoveryOutcome,
    RecoveryResult,
    recover_request,
    run_chat_pipeline,
)
from app.rag.chat_prompt import SYSTEM_PROMPT_V1, SYSTEM_PROMPT_V2, PromptBuildError
from app.rag.chat_provider import (
    ProviderUsage,
    completed,
    rate_limited,
    rejected,
    uncertain,
    unusable,
)
from app.rag.chat_request_finalization import (
    FailOutcome,
    PublishOutcome,
    PublishResult,
)
from app.rag.chat_request_registration import RegistrationOutcome, register_request
from app.rag.embedder import (
    EmbedderUnavailableError,
    EmbeddingInputError,
    EmbeddingInputTooLongError,
)
from app.rag.retrieval import RetrievalRequestError
from tests.chat_fakes import ScriptedProvider
from tests.chat_invariants import (
    assert_every_request_valid,
    assert_valid,
    state_of,
)
from tests.chat_pipeline_db import (
    add_attempt,
    attempt_history,
    execute,
    expire_lease,
    make_request,
    make_user,
    request_row,
    rows,
    snapshot,
)

P = PublishOutcome
SETTINGS = ChatSettings(
    groq_api_key=SecretStr("not-a-real-key"), daily_token_limit=10_000_000, model="m"
)
QUESTION = "What does chunk number 0 say?"
SECRET_ANSWER = "ANSWER-TEXT-MUST-NOT-LEAK"
SECRET_EXC = "EXCEPTION-TEXT-MUST-NOT-LEAK"
USAGE = ProviderUsage(prompt_tokens=50, completion_tokens=20)


# ---------------------------------------------------------------- fixtures and helpers


class FakeEmbedder:
    """Lazy like the real one: ``on_load`` runs on the first embed, ``on_embed`` on every one."""

    embedding_id = "emb"

    def __init__(self, on_load=None, on_embed=None, error=None):
        self._on_load = on_load
        self._on_embed = on_embed
        self._error = error
        self.loaded = False
        self.calls = []

    def embed_query(self, text):
        if not self.loaded:
            self.loaded = True
            if self._on_load is not None:
                self._on_load()
        if self._on_embed is not None:
            self._on_embed()
        self.calls.append(text)
        if self._error is not None:
            raise self._error
        vector = np.zeros(384, dtype=np.float32)
        vector[0] = 1.0
        return vector


def vector_literal(index):
    values = [0.0] * 384
    values[0] = 1.0
    values[1] = 0.1 * index  # chunk 0 is nearest to the query, then 1, then 2
    return "[" + ",".join(str(v) for v in values) + "]"


def make_world(owner, chunks=3):
    document = execute(
        "INSERT INTO documents (filename, owner_id, source_version, source_sha256,"
        " indexing_status, indexed_source_version, indexed_signature,"
        " indexed_embedding_id, indexed_at)"
        " VALUES ('d.txt', :o, 1, :s, 'indexed', 1, 'sig', 'emb', now()) RETURNING id",
        o=owner,
        s="b" * 64,
    ).scalar_one()
    ids = []
    for i in range(chunks):
        text = f"chunk number {i}"
        ids.append(
            execute(
                "INSERT INTO document_chunks (document_id, chunk_index, start_offset,"
                " end_offset, text, span_sha256, embedding)"
                " VALUES (:d, :i, :s, :e, :t, :h, CAST(:v AS vector)) RETURNING id",
                d=document,
                i=i,
                s=i * 100,
                e=i * 100 + len(text),
                t=text,
                h=hashlib.sha256(text.encode()).hexdigest(),
                v=vector_literal(i),
            ).scalar_one()
        )
    return ids


# A test that deliberately seeds a history no C8 service can produce (to see the pipeline refuse
# to act on it) carries ``@invalid_history_by_design``: the observer would rightly flag the seed.
# Nothing else is exempt, and the observer itself is never relaxed.
invalid_history_by_design = pytest.mark.invalid_history_by_design


@pytest.fixture(autouse=True)
def _every_history_is_legal_afterwards(request):
    """After every test, every request's complete history satisfies S1-S7 and I1-I8."""
    yield
    if "stage_c" in request.fixturenames:
        return  # every database service is faked: there is no history to observe
    if request.node.get_closest_marker("invalid_history_by_design") is None:
        assert_every_request_valid()


@pytest.fixture
def owner():
    return make_user("alice@example.com")


@pytest.fixture
def world(owner):
    return make_world(owner)


def run(
    owner, rid, provider, embedder=None, question=QUESTION, settings=SETTINGS, **kw
):
    sleeps = kw.pop("sleeps", None)
    with SessionLocal() as db:
        return run_chat_pipeline(
            db,
            owner_id=owner,
            request_id=rid,
            question=question,
            provider=provider,
            settings=settings,
            embedder=embedder or FakeEmbedder(),
            sleep=(sleeps.append if sleeps is not None else (lambda s: None)),
            **kw,
        )


def statuses(rid):
    return [(r.status, r.charged_tokens) for r in attempt_history(rid)]


def latest_attempt_id(rid):
    return attempt_history(rid)[-1].id


def message_count():
    return rows("SELECT count(*) FROM messages")[0][0]


def citation_count():
    return rows("SELECT count(*) FROM message_citations")[0][0]


def assert_failed(rid, code):
    row = request_row(rid)
    assert (row.status, row.error_code) == ("failed", code)
    assert message_count() == 0


# ---------------------------------------------------------------- success paths


def test_answer_with_citations_is_published_once(owner, world):
    rid = make_request(owner)
    provider = ScriptedProvider([completed("It says so [1] and also [2].", USAGE)])
    result = run(owner, rid, provider)
    assert result.outcome is PipelineOutcome.ANSWERED
    assert result.published.outcome is P.PUBLISHED
    assert len(provider.calls) == 1
    assert request_row(rid).status == "succeeded"
    assert statuses(rid) == [("succeeded", 70)]
    assert message_count() == 2
    assert citation_count() == 2
    _, user_message = provider.calls[0]
    assert "chunk number 0" in user_message and QUESTION in user_message
    stored = rows("SELECT role, content FROM messages ORDER BY seq")
    assert stored[0] == ("user", QUESTION)
    assert (
        stored[1][1] == "It says so [1] and also [2]."
    )  # valid markers stay in the text


def test_zero_citation_answer_is_published_with_no_citations(owner, world):
    """D9: an answer that cites nothing is a legitimate 'the sources do not say'."""
    rid = make_request(owner)
    provider = ScriptedProvider([completed("The sources do not answer this.", USAGE)])
    result = run(owner, rid, provider)
    assert result.outcome is PipelineOutcome.ANSWERED
    assert request_row(rid).status == "succeeded"
    assert citation_count() == 0
    assert message_count() == 2
    assert statuses(rid) == [("succeeded", 70)]


def test_success_without_usage_charges_the_reservation(owner, world):
    rid = make_request(owner)
    run(owner, rid, ScriptedProvider([completed("Fine [1].")]))
    ((status, charged),) = statuses(rid)
    assert (status, charged) == ("succeeded", attempt_history(rid)[0].reserved_tokens)


def test_replay_after_success_never_calls_the_provider(owner, world):
    rid = make_request(owner)
    run(owner, rid, ScriptedProvider([completed("Fine [1].", USAGE)]))
    before = snapshot()
    provider = ScriptedProvider([])
    again = run(owner, rid, provider)
    assert again.outcome is PipelineOutcome.REPLAYED_SUCCESS
    assert again.request.status == "succeeded"
    assert provider.calls == [] and snapshot() == before


def test_replay_after_failure_never_calls_the_provider(owner, world):
    rid = make_request(owner)
    run(owner, rid, ScriptedProvider([uncertain(codes.PROVIDER_TIMEOUT)]))
    before = snapshot()
    provider = ScriptedProvider([])
    again = run(owner, rid, provider)
    assert again.outcome is PipelineOutcome.REPLAYED_FAILURE
    assert again.error_code == codes.PROVIDER_TIMEOUT
    assert provider.calls == [] and snapshot() == before


# ---------------------------------------------------------------- one settlement per outcome


def test_unusable_with_usage_is_failed_with_usage(owner, world):
    rid = make_request(owner)
    result = run(owner, rid, ScriptedProvider([unusable(ProviderUsage(7, 3))]))
    assert (result.outcome, result.error_code) == (
        PipelineOutcome.FAILED,
        codes.INVALID_RESPONSE,
    )
    assert statuses(rid) == [("failed_with_usage", 10)]
    assert_failed(rid, codes.INVALID_RESPONSE)


def test_unusable_without_usage_charges_the_reservation(owner, world):
    rid = make_request(owner)
    run(owner, rid, ScriptedProvider([unusable()]))
    ((_, charged),) = statuses(rid)
    assert charged == attempt_history(rid)[0].reserved_tokens > 0
    assert_failed(rid, codes.INVALID_RESPONSE)


@pytest.mark.parametrize("code", [codes.PROVIDER_TIMEOUT, codes.PROVIDER_UNAVAILABLE])
def test_uncertain_keeps_the_reservation(owner, world, code):
    rid = make_request(owner)
    result = run(owner, rid, ScriptedProvider([uncertain(code)]))
    assert (result.outcome, result.error_code) == (PipelineOutcome.FAILED, code)
    ((status, charged),) = statuses(rid)
    assert status == "uncertain"
    assert charged == attempt_history(rid)[0].reserved_tokens > 0
    assert_failed(rid, code)


@pytest.mark.parametrize("code", [codes.PROVIDER_REJECTED, codes.PROVIDER_UNAVAILABLE])
def test_rejected_charges_nothing_and_uses_the_atomic_path(owner, world, code):
    rid = make_request(owner)
    result = run(owner, rid, ScriptedProvider([rejected(code)]))
    assert (result.outcome, result.error_code) == (PipelineOutcome.FAILED, code)
    assert statuses(rid) == [("rejected", 0)]
    assert_failed(rid, code)


def test_a_raised_provider_exception_is_uncertain_internal_error(owner, world, caplog):
    rid = make_request(owner)
    caplog.set_level(logging.DEBUG)
    result = run(owner, rid, ScriptedProvider([RuntimeError(SECRET_EXC)]))
    assert (result.outcome, result.error_code) == (
        PipelineOutcome.FAILED,
        codes.INTERNAL_ERROR,
    )
    ((status, charged),) = statuses(rid)
    assert status == "uncertain" and charged == attempt_history(rid)[0].reserved_tokens
    assert_failed(rid, codes.INTERNAL_ERROR)
    assert SECRET_EXC not in caplog.text
    assert SECRET_EXC not in repr(rows("SELECT * FROM chat_request_attempts"))
    assert SECRET_EXC not in repr(rows("SELECT * FROM chat_requests"))


# ---------------------------------------------------------------- the 429 path


def test_a_429_with_retry_after_is_retried_once_then_answers(owner, world):
    rid = make_request(owner)
    sleeps = []
    provider = ScriptedProvider([rate_limited(2000), completed("Ok [1].", USAGE)])
    result = run(owner, rid, provider, sleeps=sleeps)
    assert result.outcome is PipelineOutcome.ANSWERED
    assert sleeps == [2.0]
    assert statuses(rid) == [("rate_limited", 0), ("succeeded", 70)]
    assert len(provider.calls) == 2
    assert (
        provider.calls[0] == provider.calls[1]
    )  # the same prompt, no second retrieval


def test_a_second_429_fails_with_provider_rate_limited(owner, world):
    rid = make_request(owner)
    sleeps = []
    provider = ScriptedProvider([rate_limited(1000), rate_limited(1000)])
    result = run(owner, rid, provider, sleeps=sleeps)
    assert (result.outcome, result.error_code) == (
        PipelineOutcome.FAILED,
        codes.PROVIDER_RATE_LIMITED,
    )
    assert sleeps == [1.0]
    assert statuses(rid) == [("rate_limited", 0), ("rate_limited", 0)]
    assert_failed(rid, codes.PROVIDER_RATE_LIMITED)


def test_no_third_attempt_ever_exists_after_two_429s_even_on_replay(owner, world):
    """The approved policy is one retry: after two rate_limited attempts nothing may start."""
    rid = make_request(owner)
    provider = ScriptedProvider([rate_limited(0), rate_limited(0)])
    run(owner, rid, provider)
    assert state_of(rid) == "S6" and len(attempt_history(rid)) == 2
    again = ScriptedProvider([])
    replay = run(owner, rid, again)
    assert replay.outcome is PipelineOutcome.REPLAYED_FAILURE
    assert again.calls == [] and len(attempt_history(rid)) == 2


def test_two_429s_left_in_progress_by_a_crash_admit_no_third_attempt(owner, world):
    """State S3 with the cap already reached: the entry finalizes, it does not start."""
    rid = make_request(owner)
    add_attempt(
        rid, "rate_limited", number=1, charged=0, error_code="provider_rate_limited"
    )
    add_attempt(
        rid, "rate_limited", number=2, charged=0, error_code="provider_rate_limited"
    )
    assert state_of(rid) == "S3"
    provider = ScriptedProvider([])
    result = run(owner, rid, provider)
    assert (result.outcome, result.error_code) == (
        PipelineOutcome.FAILED,
        codes.PROVIDER_RATE_LIMITED,
    )
    assert (
        provider.calls == []
        and len(attempt_history(rid)) == 2
        and state_of(rid) == "S6"
    )


def test_a_429_without_retry_after_is_not_retried(owner, world):
    rid = make_request(owner)
    sleeps = []
    result = run(owner, rid, ScriptedProvider([rate_limited(None)]), sleeps=sleeps)
    assert (result.outcome, result.error_code) == (
        PipelineOutcome.FAILED,
        codes.PROVIDER_RATE_LIMITED,
    )
    assert sleeps == [] and statuses(rid) == [("rate_limited", 0)]
    assert_failed(rid, codes.PROVIDER_RATE_LIMITED)


def test_the_retry_sleeps_with_no_attempt_running_and_no_transaction(owner, world):
    rid = make_request(owner)
    seen = []
    with SessionLocal() as db:

        def sleeper(seconds):
            seen.append(db.in_transaction())
            seen.append(
                rows(
                    "SELECT count(*) FROM chat_request_attempts WHERE status = 'running'"
                )[0][0]
            )

        run_chat_pipeline(
            db,
            owner_id=owner,
            request_id=rid,
            question=QUESTION,
            provider=ScriptedProvider([rate_limited(0), completed("Ok.", USAGE)]),
            settings=SETTINGS,
            embedder=FakeEmbedder(),
            sleep=sleeper,
        )
    assert seen == [False, 0]


def test_the_retry_start_still_enforces_the_quota(owner, world, monkeypatch):
    rid = make_request(owner)
    original = pipeline.mark_rate_limited

    def mark_then_use_up_the_day(db, attempt_id, code):
        outcome = original(db, attempt_id, code)
        filler = make_request(owner)
        add_attempt(
            filler,
            "uncertain",
            reserved=1_000_000,
            charged=1_000_000,
            error_code="provider_timeout",
        )
        execute(
            "UPDATE chat_requests SET status = 'failed', error_code = 'provider_timeout',"
            " completed_at = clock_timestamp() + interval '1 second' WHERE id = :r",
            r=filler,
        )
        return outcome

    monkeypatch.setattr(pipeline, "mark_rate_limited", mark_then_use_up_the_day)
    provider = ScriptedProvider([rate_limited(0)])
    result = run(
        owner, rid, provider, settings=ChatSettings(SecretStr("k"), 1_000_000, "m")
    )
    assert (result.outcome, result.error_code) == (
        PipelineOutcome.FAILED,
        codes.QUOTA_EXCEEDED,
    )
    assert len(provider.calls) == 1
    assert_failed(rid, codes.QUOTA_EXCEEDED)


# ---------------------------------------------------------------- failures before the provider


def test_no_documents_fails_with_no_context(owner):
    rid = make_request(owner)
    provider = ScriptedProvider([])
    result = run(owner, rid, provider)
    assert (result.outcome, result.error_code, result.failure_kind) == (
        PipelineOutcome.FAILED,
        codes.NO_CONTEXT,
        None,
    )
    assert provider.calls == [] and attempt_history(rid) == []
    assert_failed(rid, codes.NO_CONTEXT)


def test_another_owners_documents_are_not_context(owner, world):
    stranger = make_user("mallory@example.com")
    rid = make_request(stranger)
    result = run(stranger, rid, ScriptedProvider([]))
    assert result.error_code == codes.NO_CONTEXT


def test_quota_exceeded_finalizes_without_an_attempt(owner, world):
    rid = make_request(owner)
    provider = ScriptedProvider([])
    result = run(owner, rid, provider, settings=ChatSettings(SecretStr("k"), 10, "m"))
    assert (result.outcome, result.error_code) == (
        PipelineOutcome.FAILED,
        codes.QUOTA_EXCEEDED,
    )
    assert provider.calls == [] and attempt_history(rid) == []
    assert_failed(rid, codes.QUOTA_EXCEEDED)


@pytest.mark.parametrize(
    "question", ["", "   \n\t", "has a \x00 nul", "lone \ud800 surrogate"]
)
def test_an_unstorable_question_is_an_invalid_input_failure(owner, world, question):
    """D8: expected validation failure; no embedding, no attempt, nothing charged."""
    rid = make_request(owner)
    embedder, provider = FakeEmbedder(), ScriptedProvider([])
    result = run(owner, rid, provider, embedder=embedder, question=question)
    assert (result.outcome, result.error_code, result.failure_kind) == (
        PipelineOutcome.FAILED,
        codes.INTERNAL_ERROR,
        FailureKind.INVALID_INPUT,
    )
    assert embedder.calls == [] and provider.calls == [] and attempt_history(rid) == []
    assert_failed(rid, codes.INTERNAL_ERROR)


@pytest.mark.parametrize(
    "error", [EmbedderUnavailableError("model gone"), RuntimeError(SECRET_EXC)]
)
def test_embedder_failures_are_unexpected_and_charge_nothing(
    owner, world, error, caplog
):
    rid = make_request(owner)
    caplog.set_level(logging.DEBUG)
    provider = ScriptedProvider([])
    result = run(owner, rid, provider, embedder=FakeEmbedder(error=error))
    assert (result.outcome, result.error_code, result.failure_kind) == (
        PipelineOutcome.FAILED,
        codes.INTERNAL_ERROR,
        FailureKind.UNEXPECTED,
    )
    assert provider.calls == [] and attempt_history(rid) == []
    assert_failed(rid, codes.INTERNAL_ERROR)
    assert SECRET_EXC not in caplog.text


def test_a_retrieval_integrity_failure_is_unexpected(owner, world):
    execute("UPDATE document_chunks SET text = 'tampered text!' WHERE chunk_index = 0")
    rid = make_request(owner)
    provider = ScriptedProvider([])
    result = run(owner, rid, provider)
    assert (result.error_code, result.failure_kind) == (
        codes.INTERNAL_ERROR,
        FailureKind.UNEXPECTED,
    )
    assert provider.calls == [] and attempt_history(rid) == []


@pytest.mark.parametrize(
    "error",
    [EmbeddingInputError("text must be a str"), EmbeddingInputTooLongError(0, 300)],
    ids=["wrong_type_is_a_bug", "too_long_is_the_callers"],
)
def test_embedding_input_errors_are_classified_by_their_meaning(owner, world, error):
    """D8: only the over-long question is the caller's doing; a wrong type is a bug."""
    rid = make_request(owner)
    result = run(owner, rid, ScriptedProvider([]), embedder=FakeEmbedder(error=error))
    expected = (
        FailureKind.INVALID_INPUT
        if isinstance(error, EmbeddingInputTooLongError)
        else FailureKind.UNEXPECTED
    )
    assert (result.error_code, result.failure_kind) == (codes.INTERNAL_ERROR, expected)
    assert attempt_history(rid) == []
    assert_failed(rid, codes.INTERNAL_ERROR)


@pytest.mark.parametrize(
    ("name", "error"),
    [
        ("retrieve_chunks", RetrievalRequestError("bad request")),
        ("build_prompt", PromptBuildError("bad prompt")),
    ],
)
def test_validation_errors_from_retrieval_and_prompt_are_invalid_input(
    owner, world, monkeypatch, name, error
):
    def boom(*a, **k):
        raise error

    monkeypatch.setattr(pipeline, name, boom)
    rid = make_request(owner)
    provider = ScriptedProvider([])
    result = run(owner, rid, provider)
    assert (result.error_code, result.failure_kind) == (
        codes.INTERNAL_ERROR,
        FailureKind.INVALID_INPUT,
    )
    assert provider.calls == [] and attempt_history(rid) == []


# ---------------------------------------------------------------- D10: unpublishable answers


@pytest.mark.parametrize("content", ["bad \x00 nul", "lone \ud800 surrogate", "[9]"])
def test_an_unstorable_answer_fails_as_invalid_response(owner, world, content):
    rid = make_request(owner)
    result = run(owner, rid, ScriptedProvider([completed(content, USAGE)]))
    assert (result.outcome, result.error_code) == (
        PipelineOutcome.FAILED,
        codes.INVALID_RESPONSE,
    )
    assert statuses(rid) == [("failed_with_usage", 70)]
    assert_failed(rid, codes.INVALID_RESPONSE)


def test_an_unstorable_answer_without_usage_charges_the_reservation(owner, world):
    rid = make_request(owner)
    run(owner, rid, ScriptedProvider([completed("bad \x00 nul")]))
    ((_, charged),) = statuses(rid)
    assert charged == attempt_history(rid)[0].reserved_tokens
    assert_failed(rid, codes.INVALID_RESPONSE)


BLANKS = ["  ", "\t", "\n", "\r\n", " \t\n ", "\u00a0", "\u2003", "\x0b\x0c"]


@pytest.mark.parametrize("blank", BLANKS)
def test_is_storable_rejects_every_whitespace_only_string(blank):
    assert pipeline._is_storable(blank) is False
    assert pipeline._is_storable("") is False
    assert pipeline._is_storable("a") is True
    assert pipeline._is_storable(f"{blank}a{blank}") is True


# A tab at the start of a line is indented code, and code is content: "\t[9]\t" is published.
MARKER_BLANKS = [blank for blank in BLANKS if blank != "\t"]


@pytest.mark.parametrize("blank", MARKER_BLANKS)
@pytest.mark.parametrize("with_usage", [True, False], ids=["usage", "no_usage"])
def test_an_answer_of_only_an_invalid_marker_and_blanks_fails_as_invalid_response(
    owner, world, blank, with_usage
):
    """Nothing but an invalid marker and whitespace is never published."""
    rid = make_request(owner)
    provider = ScriptedProvider(
        [completed(f"{blank}[9]{blank}", USAGE if with_usage else None)]
    )
    result = run(owner, rid, provider)
    assert (result.outcome, result.error_code) == (
        PipelineOutcome.FAILED,
        codes.INVALID_RESPONSE,
    )
    (attempt,) = attempt_history(rid)
    if with_usage:
        assert (attempt.status, attempt.charged_tokens) == ("failed_with_usage", 70)
    else:
        assert attempt.charged_tokens == attempt.reserved_tokens > 0
    assert_failed(rid, codes.INVALID_RESPONSE)


def test_malformed_citation_markers_do_not_make_an_answer_unpublishable(owner, world):
    rid = make_request(owner)
    result = run(
        owner, rid, ScriptedProvider([completed("See [9] and [x] and [1].", USAGE)])
    )
    assert result.outcome is PipelineOutcome.ANSWERED
    assert citation_count() == 1


# ---------------------------------------------------------------- citations: published as generated


def citation_rows():
    return [
        tuple(r)
        for r in rows(
            "SELECT ordinal, marker FROM message_citations ORDER BY message_id, ordinal"
        )
    ]


def invalid_marker_messages(caplog):
    return [
        r.getMessage()
        for r in caplog.records
        if "invalid_citation_markers" in r.getMessage()
    ]


# (answer, the stored (ordinal, marker) rows, the number of invalid markers)
PUBLISHED_ANSWERS = [
    ("Valid [1] and [2].", [(1, 1), (2, 2)], 0),
    ("The sources do not answer this.", [], 0),
    ("Claim [9].", [], 1),
    ("Claim [9] and [2].", [(1, 2)], 1),
    ("[3] then [1] [9] [2]", [(1, 3), (2, 1), (3, 2)], 1),
    ("**bold [9]** [1] `[9]`", [(1, 1)], 1),
    ("[1] a [[9]1] b", [(1, 1)], 1),
    ("arr[0] and Section [12] [007]", [], 3),
    ("Only code `[1]` and `[9]`.", [], 0),
    ("```\na[0] = x[1]\n```\nsee [2]", [(1, 2)], 0),
    ("~~~\narr[0]\n~~~\n[3]", [(1, 3)], 0),
    ("text\n\n    arr[0]\n\n  [1] keeps  its\tspacing \r\n", [(1, 1)], 0),
    ("Only a list [1, 9] and a range [1-3].", [], 0),
    ("\t[9]", [], 0),  # indented code is content, not an invalid marker
    ("    [1]", [], 0),  # code: no citation, and the answer is still published
    ("[9]\n\n    [1]", [], 1),
]


@pytest.mark.parametrize(("content", "citations", "invalid"), PUBLISHED_ANSWERS)
def test_an_answer_is_published_exactly_as_generated(
    owner, world, caplog, content, citations, invalid
):
    caplog.set_level(logging.DEBUG)
    rid = make_request(owner)
    provider = ScriptedProvider([completed(content, USAGE)])
    result = run(owner, rid, provider)
    assert result.outcome is PipelineOutcome.ANSWERED
    assert len(provider.calls) == 1
    assert request_row(rid).status == "succeeded"
    assert statuses(rid) == [("succeeded", 70)]
    stored = rows("SELECT content FROM messages WHERE role = 'assistant'")
    assert [r[0] for r in stored] == [content]
    assert citation_rows() == citations
    expected_log = (
        [f"chat pipeline request_id={rid} invalid_citation_markers={invalid}"]
        if invalid
        else []
    )
    assert invalid_marker_messages(caplog) == expected_log


def test_replay_after_publishing_invalid_markers_never_calls_the_provider(
    owner, world
):
    rid = make_request(owner)
    run(owner, rid, ScriptedProvider([completed("Claim [9] and [1].", USAGE)]))
    before = snapshot()
    provider = ScriptedProvider([])
    again = run(owner, rid, provider)
    assert again.outcome is PipelineOutcome.REPLAYED_SUCCESS
    assert provider.calls == [] and snapshot() == before
    assert statuses(rid) == [("succeeded", 70)]


@pytest.mark.parametrize("with_usage", [True, False], ids=["usage", "no_usage"])
@pytest.mark.parametrize("content", ["[9]", " [9][8]\n[007] "])
def test_an_answer_of_only_invalid_markers_is_charged_once_and_publishes_nothing(
    owner, world, content, with_usage
):
    rid = make_request(owner)
    provider = ScriptedProvider([completed(content, USAGE if with_usage else None)])
    result = run(owner, rid, provider)
    assert (result.outcome, result.error_code) == (
        PipelineOutcome.FAILED,
        codes.INVALID_RESPONSE,
    )
    assert len(provider.calls) == 1
    (attempt,) = attempt_history(rid)
    if with_usage:
        assert (attempt.status, attempt.charged_tokens) == ("failed_with_usage", 70)
    else:
        assert attempt.status == "uncertain"
        assert attempt.charged_tokens == attempt.reserved_tokens > 0
    assert_failed(rid, codes.INVALID_RESPONSE)
    assert (message_count(), citation_count()) == (0, 0)

    before = snapshot()
    replay_provider = ScriptedProvider([])
    again = run(owner, rid, replay_provider)
    assert (again.outcome, again.error_code) == (
        PipelineOutcome.REPLAYED_FAILURE,
        codes.INVALID_RESPONSE,
    )
    assert replay_provider.calls == [] and snapshot() == before


def test_the_invalid_marker_log_line_carries_no_answer_or_source_text(
    owner, world, caplog
):
    caplog.set_level(logging.DEBUG)
    for content in (f"{SECRET_ANSWER} [9]", f"{SECRET_ANSWER} [1] [[9]1]"):
        run(owner, make_request(owner), ScriptedProvider([completed(content, USAGE)]))
    assert len(invalid_marker_messages(caplog)) == 2
    for forbidden in (QUESTION, SECRET_ANSWER, "chunk number", "[1]", "[9]", "d.txt"):
        assert forbidden not in caplog.text


def test_a_citation_step_that_raises_settles_as_internal_error(
    owner, world, monkeypatch, caplog
):
    caplog.set_level(logging.DEBUG)

    def boom(*args, **kwargs):
        raise RuntimeError(SECRET_EXC)

    monkeypatch.setattr(pipeline, "resolve_citations", boom)
    rid = make_request(owner)
    content = f"{SECRET_ANSWER} [1] [9]"
    result = run(owner, rid, ScriptedProvider([completed(content, USAGE)]))
    assert (result.outcome, result.error_code) == (
        PipelineOutcome.FAILED,
        codes.INTERNAL_ERROR,
    )
    assert statuses(rid) == [("failed_with_usage", 70)]
    assert_failed(rid, codes.INTERNAL_ERROR)
    assert (message_count(), citation_count()) == (0, 0)
    assert SECRET_EXC not in caplog.text and SECRET_ANSWER not in caplog.text


# ---------------------------------------------------------------- the active prompt


def test_every_provider_call_receives_the_v1_system_prompt(owner, world):
    provider = ScriptedProvider([rate_limited(10), completed("Fine [1].", USAGE)])
    result = run(owner, make_request(owner), provider)
    assert result.outcome is PipelineOutcome.ANSWERED
    # the first call and the retry, exactly as the provider received them
    assert [system for system, _ in provider.calls] == [SYSTEM_PROMPT_V1] * 2
    assert SYSTEM_PROMPT_V1 != SYSTEM_PROMPT_V2


# ---------------------------------------------------------------- D11: transaction boundaries


def test_no_transaction_is_open_during_embedding_including_first_load(owner, world):
    rid = make_request(owner)
    observations = []
    with SessionLocal() as db:

        def check(label):
            return lambda: observations.append((label, db.in_transaction()))

        embedder = FakeEmbedder(on_load=check("load"), on_embed=check("embed"))
        provider = ScriptedProvider(
            [completed("Ok [1].", USAGE)],
            on_call=lambda n: observations.append(("provider", db.in_transaction())),
        )
        result = run_chat_pipeline(
            db,
            owner_id=owner,
            request_id=rid,
            question=QUESTION,
            provider=provider,
            settings=SETTINGS,
            embedder=embedder,
        )
    assert result.outcome is PipelineOutcome.ANSWERED
    assert observations == [("load", False), ("embed", False), ("provider", False)]


def test_embedding_sits_between_closed_transactions_and_retrieval_is_read_only(
    owner, world
):
    rid = make_request(owner)
    order = []
    statements = []
    with SessionLocal() as db:

        @event.listens_for(db, "after_begin")
        def began(session, transaction, connection):
            order.append("begin")

        @event.listens_for(db, "after_transaction_end")
        def ended(session, transaction):
            order.append("end")

        @event.listens_for(db.get_bind(), "before_cursor_execute")
        def saw(conn, cursor, statement, parameters, context, executemany):
            order.append("sql")
            statements.append(statement)

        try:
            run_chat_pipeline(
                db,
                owner_id=owner,
                request_id=rid,
                question=QUESTION,
                provider=ScriptedProvider([completed("Ok [1].", USAGE)]),
                settings=SETTINGS,
                embedder=FakeEmbedder(on_embed=lambda: order.append("embed")),
            )
        finally:
            event.remove(db.get_bind(), "before_cursor_execute", saw)
    before_embed = order[: order.index("embed")]
    assert before_embed.count("begin") == before_embed.count("end")  # nothing open
    after_embed = order[order.index("embed") + 1 :]
    retrieval_at = next(
        i for i, s in enumerate(statements) if "document_chunks" in s and "SELECT" in s
    )
    assert "document_chunks" in statements[retrieval_at]
    assert after_embed[0] == "begin"  # retrieval opens its own transaction


def test_a_session_with_a_transaction_open_is_refused(owner, world):
    rid = make_request(owner)
    with SessionLocal() as db:
        db.execute(select(1))
        with pytest.raises(PipelineArgumentError):
            run_chat_pipeline(
                db,
                owner_id=owner,
                request_id=rid,
                question=QUESTION,
                provider=ScriptedProvider([]),
                settings=SETTINGS,
                embedder=FakeEmbedder(),
            )


@pytest.mark.parametrize("bad", [0, -1, True, "1", None])
def test_bad_ids_are_rejected(bad):
    kwargs = {
        "question": QUESTION,
        "provider": ScriptedProvider([]),
        "settings": SETTINGS,
    }
    with SessionLocal() as db:
        with pytest.raises(PipelineArgumentError):
            run_chat_pipeline(db, owner_id=bad, request_id=1, **kwargs)
        with pytest.raises(PipelineArgumentError):
            run_chat_pipeline(db, owner_id=1, request_id=bad, **kwargs)


# ---------------------------------------------------------------- recovery and the guard race


def test_not_found_and_other_owner(owner, world):
    assert (
        run(owner, 999_999, ScriptedProvider([])).outcome is PipelineOutcome.NOT_FOUND
    )
    stranger = make_user("mallory@example.com")
    rid = make_request(owner)
    assert run(stranger, rid, ScriptedProvider([])).outcome is PipelineOutcome.NOT_FOUND


def test_a_live_attempt_elsewhere_means_no_generation(owner, world):
    rid = make_request(owner)
    add_attempt(rid, "running", started="now")
    provider = ScriptedProvider([])
    before = snapshot()
    result = run(owner, rid, provider)
    assert result.outcome is PipelineOutcome.IN_PROGRESS_ELSEWHERE
    assert provider.calls == [] and snapshot() == before


def test_an_expired_started_attempt_is_finalized_without_a_second_generation(
    owner, world
):
    rid = make_request(owner)
    add_attempt(rid, "running", started="now")
    expire_lease(latest_attempt_id(rid))
    provider = ScriptedProvider([])
    result = run(owner, rid, provider)
    assert (result.outcome, result.error_code) == (
        PipelineOutcome.FAILED,
        codes.LEASE_EXPIRED,
    )
    assert provider.calls == []
    assert [s for s, _ in statuses(rid)] == ["uncertain"]
    assert_failed(rid, codes.LEASE_EXPIRED)


def test_an_expired_unstarted_attempt_is_abandoned_and_generation_proceeds(
    owner, world
):
    rid = make_request(owner)
    add_attempt(rid, "running", started=None)
    expire_lease(latest_attempt_id(rid))
    result = run(owner, rid, ScriptedProvider([completed("Ok [1].", USAGE)]))
    assert result.outcome is PipelineOutcome.ANSWERED
    assert [s for s, _ in statuses(rid)] == ["abandoned", "succeeded"]


def test_the_admission_guard_race_falls_back_to_finalize_only(
    owner, world, monkeypatch
):
    """Recovery looked first and saw nothing; a paid attempt appeared before start_attempt."""
    rid = make_request(owner)

    def late_recovery(db, owner_id, request_id):
        add_attempt(
            request_id,
            "uncertain",
            reserved=10,
            charged=10,
            error_code="provider_timeout",
        )
        return RecoveryResult(RecoveryOutcome.PROCEED)

    monkeypatch.setattr(pipeline, "recover_request", late_recovery)
    provider = ScriptedProvider([])
    result = run(owner, rid, provider)
    assert (result.outcome, result.error_code) == (
        PipelineOutcome.FAILED,
        codes.PROVIDER_TIMEOUT,
    )
    assert provider.calls == []
    assert statuses(rid) == [("uncertain", 10)]  # nothing new was started or charged
    assert_failed(rid, codes.PROVIDER_TIMEOUT)


@invalid_history_by_design
def test_the_guard_fallback_never_publishes_on_an_impossible_succeeded_attempt(
    owner, world, monkeypatch
):
    rid = make_request(owner)

    def late_recovery(db, owner_id, request_id):
        add_attempt(request_id, "succeeded", reserved=10, charged=10)
        return RecoveryResult(RecoveryOutcome.PROCEED)

    monkeypatch.setattr(pipeline, "recover_request", late_recovery)
    provider = ScriptedProvider([])
    result = run(owner, rid, provider)
    assert result.outcome is PipelineOutcome.INCONSISTENT
    assert provider.calls == [] and request_row(rid).status == "in_progress"


def test_a_worker_that_started_between_recovery_and_start_wins(
    owner, world, monkeypatch
):
    """Recovery saw nothing; another worker's live attempt appeared before start_attempt."""
    rid = make_request(owner)

    def late_recovery(db, owner_id, request_id):
        add_attempt(request_id, "running", started=None)
        return RecoveryResult(RecoveryOutcome.PROCEED)

    monkeypatch.setattr(pipeline, "recover_request", late_recovery)
    provider = ScriptedProvider([])
    result = run(owner, rid, provider)
    assert result.outcome is PipelineOutcome.IN_PROGRESS_ELSEWHERE
    assert provider.calls == [] and request_row(rid).status == "in_progress"
    assert [s for s, _ in statuses(rid)] == ["running"]  # the other worker's, untouched


def test_two_earlier_429s_end_retries_and_finalize_as_rate_limited(owner, world):
    rid = make_request(owner)
    add_attempt(
        rid, "rate_limited", number=1, charged=0, error_code=codes.PROVIDER_RATE_LIMITED
    )
    add_attempt(
        rid, "rate_limited", number=2, charged=0, error_code=codes.PROVIDER_RATE_LIMITED
    )
    provider = ScriptedProvider([])
    result = run(owner, rid, provider)
    assert (result.outcome, result.error_code) == (
        PipelineOutcome.FAILED,
        codes.PROVIDER_RATE_LIMITED,
    )
    assert provider.calls == [] and len(attempt_history(rid)) == 2
    assert_failed(rid, codes.PROVIDER_RATE_LIMITED)


# ---------------------------------------------------------------- stale workers stop


def test_a_lease_that_expires_during_generation_stops_publication(owner, world):
    rid = make_request(owner)
    provider = ScriptedProvider(
        [completed("Ok [1].", USAGE)],
        on_call=lambda n: expire_lease(latest_attempt_id(rid)),
    )
    result = run(owner, rid, provider)
    assert result.outcome is PipelineOutcome.STOPPED
    assert request_row(rid).status == "in_progress" and message_count() == 0
    assert [s for s, _ in statuses(rid)] == ["running"]  # recovery settles it later
    assert len(provider.calls) == 1


def test_recovery_finishing_first_turns_a_late_publish_into_a_replay(owner, world):
    rid = make_request(owner)

    def takeover(n):
        expire_lease(latest_attempt_id(rid))
        with SessionLocal() as other:
            recover_request(other, owner, rid)

    provider = ScriptedProvider([completed("Ok [1].", USAGE)], on_call=takeover)
    result = run(owner, rid, provider)
    assert (result.outcome, result.error_code) == (
        PipelineOutcome.REPLAYED_FAILURE,
        codes.LEASE_EXPIRED,
    )
    assert message_count() == 0 and len(provider.calls) == 1
    assert [s for s, _ in statuses(rid)] == ["uncertain"]


@pytest.mark.parametrize(
    "result_",
    [uncertain(codes.PROVIDER_TIMEOUT), rejected(), unusable(ProviderUsage(1, 1))],
    ids=["uncertain", "rejected", "unusable"],
)
def test_a_stale_failure_settlement_writes_nothing(owner, world, result_):
    rid = make_request(owner)
    provider = ScriptedProvider(
        [result_], on_call=lambda n: expire_lease(latest_attempt_id(rid))
    )
    result = run(owner, rid, provider)
    assert result.outcome is PipelineOutcome.STOPPED
    assert request_row(rid).status == "in_progress"
    assert [s for s, _ in statuses(rid)] == ["running"]


def test_a_stale_429_stops_without_sleeping(owner, world):
    rid = make_request(owner)
    sleeps = []
    provider = ScriptedProvider(
        [rate_limited(1000)], on_call=lambda n: expire_lease(latest_attempt_id(rid))
    )
    result = run(owner, rid, provider, sleeps=sleeps)
    assert result.outcome is PipelineOutcome.STOPPED and sleeps == []


@pytest.mark.parametrize(
    "outcome", [P.REQUEST_NOT_FOUND, P.NOT_RUNNING, P.LEASE_EXPIRED, P.WRONG_PHASE]
)
def test_fence_outcomes_from_publish_stop_without_further_writes(
    owner, world, monkeypatch, outcome
):
    rid = make_request(owner)
    monkeypatch.setattr(
        pipeline, "publish_success", lambda *a, **k: PublishResult(outcome)
    )
    result = run(owner, rid, ScriptedProvider([completed("Ok [1].", USAGE)]))
    assert result.outcome is PipelineOutcome.STOPPED
    assert [s for s, _ in statuses(rid)] == [
        "running"
    ]  # untouched; lease expiry settles it


def test_invalid_citations_from_publish_fail_as_invalid_response(
    owner, world, monkeypatch
):
    rid = make_request(owner)
    monkeypatch.setattr(
        pipeline, "publish_success", lambda *a, **k: PublishResult(P.INVALID_CITATIONS)
    )
    result = run(owner, rid, ScriptedProvider([completed("Ok [1].", USAGE)]))
    assert (result.outcome, result.error_code) == (
        PipelineOutcome.FAILED,
        codes.INVALID_RESPONSE,
    )
    assert statuses(rid) == [("failed_with_usage", 70)]
    assert_failed(rid, codes.INVALID_RESPONSE)


def test_a_conversation_deleted_during_generation_fails_and_charges_usage(owner, world):
    conversation = execute(
        "INSERT INTO conversations (owner_id) VALUES (:o) RETURNING id", o=owner
    ).scalar_one()
    rid = make_request(owner)
    execute(
        "UPDATE chat_requests SET creates_conversation = false, conversation_id = :c"
        " WHERE id = :r",
        c=conversation,
        r=rid,
    )
    provider = ScriptedProvider(
        [completed("Ok [1].", USAGE)],
        on_call=lambda n: execute(
            "DELETE FROM conversations WHERE id = :c", c=conversation
        ),
    )
    result = run(owner, rid, provider)
    assert (result.outcome, result.error_code) == (
        PipelineOutcome.FAILED,
        codes.CONVERSATION_NOT_FOUND,
    )
    assert statuses(rid) == [("failed_with_usage", 70)]


def test_a_publish_exception_settles_with_usage_and_leaks_nothing(
    owner, world, monkeypatch, caplog
):
    rid = make_request(owner)
    caplog.set_level(logging.DEBUG)

    def boom(*a, **k):
        raise RuntimeError(SECRET_EXC)

    monkeypatch.setattr(pipeline, "publish_success", boom)
    result = run(
        owner, rid, ScriptedProvider([completed(SECRET_ANSWER + " [1]", USAGE)])
    )
    assert (result.outcome, result.error_code) == (
        PipelineOutcome.FAILED,
        codes.INTERNAL_ERROR,
    )
    assert statuses(rid) == [("failed_with_usage", 70)]
    assert SECRET_EXC not in caplog.text and SECRET_ANSWER not in caplog.text
    assert_failed(rid, codes.INTERNAL_ERROR)


# ---------------------------------------------------------------- failures between start and call


def test_a_failure_marking_the_attempt_started_fails_before_the_call(
    owner, world, monkeypatch
):
    rid = make_request(owner)

    def boom(db, attempt_id):
        raise RuntimeError(SECRET_EXC)

    monkeypatch.setattr(pipeline, "mark_llm_started", boom)
    provider = ScriptedProvider([])
    result = run(owner, rid, provider)
    assert (result.outcome, result.error_code, result.failure_kind) == (
        PipelineOutcome.FAILED,
        codes.INTERNAL_ERROR,
        FailureKind.UNEXPECTED,
    )
    assert provider.calls == []
    assert statuses(rid) == [("failed_before_call", 0)]
    assert_failed(rid, codes.INTERNAL_ERROR)


def test_an_error_after_the_start_marker_committed_is_left_for_lease_expiry(
    owner, world, monkeypatch
):
    """The mark committed, then the call raised: fail_before_call must refuse (WRONG_PHASE)."""
    rid = make_request(owner)
    real = pipeline.mark_llm_started

    def commit_then_raise(db, attempt_id):
        real(db, attempt_id)
        raise RuntimeError("connection dropped after commit")

    monkeypatch.setattr(pipeline, "mark_llm_started", commit_then_raise)
    provider = ScriptedProvider([])
    result = run(owner, rid, provider)
    assert result.outcome is PipelineOutcome.STOPPED
    assert provider.calls == []
    assert [s for s, _ in statuses(rid)] == ["running"]
    assert request_row(rid).status == "in_progress"
    # a later entry settles it through R2/R4, with no second generation
    monkeypatch.setattr(pipeline, "mark_llm_started", real)
    expire_lease(latest_attempt_id(rid))
    later_provider = ScriptedProvider([])
    later = run(owner, rid, later_provider)
    assert (later.outcome, later.error_code) == (
        PipelineOutcome.FAILED,
        codes.LEASE_EXPIRED,
    )
    assert later_provider.calls == []


def test_a_lost_mark_started_fence_stops(owner, world, monkeypatch):
    rid = make_request(owner)
    monkeypatch.setattr(
        pipeline,
        "mark_llm_started",
        lambda db, attempt_id: TransitionOutcome.LEASE_EXPIRED,
    )
    provider = ScriptedProvider([])
    result = run(owner, rid, provider)
    assert result.outcome is PipelineOutcome.STOPPED and provider.calls == []


# ---------------------------------------------------------------- logging and structure


def test_logs_carry_no_question_answer_chunk_or_secret(owner, world, caplog):
    caplog.set_level(logging.DEBUG)
    rid = make_request(owner)
    run(owner, rid, ScriptedProvider([completed(SECRET_ANSWER + " [1]", USAGE)]))
    rid2 = make_request(owner)
    run(owner, rid2, ScriptedProvider([RuntimeError(SECRET_EXC)]))
    for forbidden in (
        QUESTION,
        SECRET_ANSWER,
        SECRET_EXC,
        "chunk number",
        "not-a-real-key",
    ):
        assert forbidden not in caplog.text


def test_the_orchestration_is_a_langgraph_state_graph_without_checkpointer_or_callbacks():
    import inspect

    source = inspect.getsource(pipeline.run_chat_pipeline)
    assert "StateGraph" in source and ".compile()" in source
    assert "checkpointer" not in source and "callbacks" not in source


# ---------------------------------------------------------------- the observer, mid-flight


def test_the_observer_sees_the_expected_state_at_every_point_of_a_429_retry(
    owner, world
):
    rid = make_request(owner)
    seen = []

    def provider_called(n):
        seen.append(("provider", n, state_of(rid)))
        assert_valid(rid)

    def slept(seconds):
        seen.append(("sleep", None, state_of(rid)))
        assert_valid(rid)

    provider = ScriptedProvider(
        [rate_limited(0), completed("Ok [1].", USAGE)], on_call=provider_called
    )
    assert state_of(rid) == "S1"
    with SessionLocal() as db:
        run_chat_pipeline(
            db,
            owner_id=owner,
            request_id=rid,
            question=QUESTION,
            provider=provider,
            settings=SETTINGS,
            embedder=FakeEmbedder(),
            sleep=slept,
        )
    assert seen == [("provider", 1, "S2"), ("sleep", None, "S3"), ("provider", 2, "S2")]
    assert state_of(rid) == "S7"


def test_the_observer_sees_s2_during_generation_and_s6_after_a_failure(owner, world):
    rid = make_request(owner)
    seen = []
    provider = ScriptedProvider(
        [uncertain(codes.PROVIDER_TIMEOUT)],
        on_call=lambda n: seen.append(state_of(rid)),
    )
    run(owner, rid, provider)
    assert seen == ["S2"] and state_of(rid) == "S6"


# ---------------------------------------------------------------- concurrency and crashes


class SlowProvider:
    """Thread-safe: counts calls and holds each one open long enough for the others to arrive."""

    def __init__(self, seconds=0.4):
        self.calls = 0
        self._seconds = seconds
        self._lock = __import__("threading").Lock()

    def generate(self, system_message, user_message):
        import time

        with self._lock:
            self.calls += 1
        time.sleep(self._seconds)
        return completed("Ok [1].", USAGE)


def test_concurrent_entries_for_one_request_make_exactly_one_generation(owner, world):
    from tests.chat_pipeline_db import run_threads

    rid = make_request(owner)
    provider = SlowProvider()

    def work(db, i):
        return run_chat_pipeline(
            db,
            owner_id=owner,
            request_id=rid,
            question=QUESTION,
            provider=provider,
            settings=SETTINGS,
            embedder=FakeEmbedder(),
            sleep=lambda s: None,
        )

    results = run_threads(6, work)
    outcomes = [r.outcome for r in results]
    assert provider.calls == 1
    assert outcomes.count(PipelineOutcome.ANSWERED) == 1
    assert set(outcomes) <= {
        PipelineOutcome.ANSWERED,
        PipelineOutcome.IN_PROGRESS_ELSEWHERE,
        PipelineOutcome.REPLAYED_SUCCESS,
    }
    assert statuses(rid) == [("succeeded", 70)] and message_count() == 2


def test_a_late_entry_after_the_answer_replays_it_and_never_generates_again(
    owner, world
):
    rid = make_request(owner)
    first = SlowProvider(0)
    run(owner, rid, first)
    second = SlowProvider(0)
    again = run(owner, rid, second)
    assert again.outcome is PipelineOutcome.REPLAYED_SUCCESS
    assert (first.calls, second.calls) == (1, 0)
    assert len(attempt_history(rid)) == 1


CRASH_IN_PROVIDER = """
import os, sys
import numpy as np
from pydantic import SecretStr
from app.core.chat_config import ChatSettings
from app.core.database import SessionLocal
from app.rag.chat_pipeline import run_chat_pipeline

class Embedder:
    embedding_id = "emb"
    def embed_query(self, text):
        v = np.zeros(384, dtype=np.float32); v[0] = 1.0
        return v

class Provider:
    def generate(self, system_message, user_message):
        os._exit(17)  # the process dies mid-generation: attempt started, nothing settled

with SessionLocal() as db:
    run_chat_pipeline(
        db, owner_id=int(sys.argv[1]), request_id=int(sys.argv[2]), question=sys.argv[3],
        provider=Provider(), settings=ChatSettings(SecretStr("k"), 10_000_000, "m"),
        embedder=Embedder(),
    )
os._exit(0)
"""


def test_a_crash_during_generation_is_recovered_without_a_second_generation(
    owner, world
):
    import os
    import subprocess
    import sys
    from pathlib import Path

    rid = make_request(owner)
    done = subprocess.run(
        [sys.executable, "-c", CRASH_IN_PROVIDER, str(owner), str(rid), QUESTION],
        cwd=Path(__file__).resolve().parent.parent,
        env=os.environ.copy(),
        capture_output=True,
        text=True,
        timeout=120,
        check=False,
    )
    assert done.returncode == 17, done.stderr
    assert state_of(rid) == "S2"  # started, running, lease still live
    assert_valid(rid)

    # while the lease is live, a replay must not start anything
    live = ScriptedProvider([])
    assert run(owner, rid, live).outcome is PipelineOutcome.IN_PROGRESS_ELSEWHERE
    assert live.calls == []

    # once the lease has expired, the replay settles it and fails the request: no new generation
    expire_lease(latest_attempt_id(rid))
    later = ScriptedProvider([])
    result = run(owner, rid, later)
    assert (result.outcome, result.error_code) == (
        PipelineOutcome.FAILED,
        codes.LEASE_EXPIRED,
    )
    assert later.calls == []
    assert [(s, c) for s, c in statuses(rid)] == [
        ("uncertain", attempt_history(rid)[0].reserved_tokens)
    ]
    assert state_of(rid) == "S6"
    assert (
        run(owner, rid, ScriptedProvider([])).outcome
        is PipelineOutcome.REPLAYED_FAILURE
    )


# ---------------------------------------------------------------- contextualization (Stage C)
#
# None of these tests touches a database: every service the pipeline calls is faked, so they
# also run with ``--noconftest``.

REWRITE = "What does chunk number 0 say about indexing?"
CONTEXT_MODULES = (
    "app.rag.chat_contextualization_step",
    "app.rag.chat_contextualize",
    "app.rag.chat_history",
    "app.rag.chat_rewrite_accounting",
)
APP_ROOT = Path(pipeline.__file__).resolve().parents[1]


class FakeDb:
    def __init__(self):
        self.open = False
        self.rollbacks = 0

    def in_transaction(self):
        return self.open

    @contextlib.contextmanager
    def begin(self):
        assert not self.open
        self.open = True
        try:
            yield
        finally:
            self.open = False

    def rollback(self):
        self.rollbacks += 1
        self.open = False


class StageC:
    """The pipeline's services replaced by recorders; one successful generation by default."""

    def __init__(self, monkeypatch):
        self.db = FakeDb()
        self.recoveries = [RecoveryResult(RecoveryOutcome.PROCEED)]
        self.calls = []  # service names, in order
        self.prompted = []
        self.published = []
        self.failed = []
        self.chunks = ()
        self.embedder = FakeEmbedder()
        self.provider = ScriptedProvider([completed("An answer.", USAGE)])
        for name in (
            "recover_request",
            "retrieve_chunks",
            "build_prompt",
            "start_attempt",
            "mark_llm_started",
            "publish_success",
            "fail_request",
        ):
            monkeypatch.setattr(pipeline, name, getattr(self, name))

    def recover_request(self, db, owner_id, request_id):
        self.calls.append("recover")
        return self.recoveries.pop(0)

    def retrieve_chunks(self, db, **kwargs):
        self.calls.append("retrieve")
        return self.chunks

    def build_prompt(self, question, chunks):
        self.calls.append("prompt")
        self.prompted.append(question)
        return SimpleNamespace(
            system_message="system",
            user_message=question,
            reservation_tokens=100,
            sources=(),
        )

    def start_attempt(self, db, owner_id, request_id, **kwargs):
        self.calls.append("start")
        return SimpleNamespace(outcome=AttemptStartOutcome.STARTED, attempt_id=11)

    def mark_llm_started(self, db, attempt_id):
        self.calls.append("mark")
        return TransitionOutcome.APPLIED

    def publish_success(self, db, owner_id, request_id, attempt_id, **kwargs):
        self.calls.append("publish")
        self.published.append(kwargs)
        return SimpleNamespace(outcome=P.PUBLISHED)

    def fail_request(self, db, owner_id, request_id, code):
        self.calls.append("fail")
        self.failed.append(code)
        return SimpleNamespace(outcome=FailOutcome.FAILED)

    def run(self, contextualizer=None, question=QUESTION, db=None):
        return run_chat_pipeline(
            db if db is not None else self.db,
            owner_id=1,
            request_id=2,
            question=question,
            provider=self.provider,
            settings=SETTINGS,
            embedder=self.embedder,
            sleep=lambda s: None,
            contextualizer=contextualizer,
        )

    def assert_nothing_after_recovery(self):
        assert set(self.calls) <= {"recover"}
        assert self.embedder.calls == []
        assert self.provider.calls == []


@pytest.fixture
def stage_c(monkeypatch):
    return StageC(monkeypatch)


class Contextualizer:
    def __init__(self, answer, effect=None):
        self.answer = answer
        self.effect = effect
        self.calls = []

    def __call__(self, db, **kwargs):
        self.calls.append((db, kwargs, db.in_transaction()))
        if self.effect is not None:
            self.effect(db)
        return self.answer


def use_original(question=QUESTION):
    return step.ContextDecision(
        step.ContextAction.USE_ORIGINAL,
        step.ContextReason.PLAN_FALLBACK,
        original_question=question,
    )


def use_rewrite(question=QUESTION):
    return step.ContextDecision(
        step.ContextAction.USE_REWRITE,
        step.ContextReason.REWRITE_ACCEPTED,
        rewrite=Contextualization(ContextStatus.REWRITTEN, question, REWRITE),
    )


def stop(reason):
    kind = step._REASON_RULES[reason][1]
    return step.ContextDecision(step.ContextAction.STOP, reason, stop_kind=kind)


def finalized():
    return stop(step.ContextReason.REQUEST_NOT_IN_PROGRESS)


STOP_REASONS = [
    reason
    for reason, (action, _) in step._REASON_RULES.items()
    if action is step.ContextAction.STOP
]


@pytest.mark.parametrize(
    ("decide", "query"),
    [(None, QUESTION), (use_original, QUESTION), (use_rewrite, REWRITE)],
    ids=["absent", "use_original", "use_rewrite"],
)
def test_the_chosen_query_is_retrieved_and_prompted_and_the_question_stored(
    stage_c, decide, query
):
    contextualizer = None if decide is None else Contextualizer(decide())
    result = stage_c.run(contextualizer)
    assert result.outcome is PipelineOutcome.ANSWERED
    assert stage_c.embedder.calls == [query]
    assert stage_c.prompted == [query]
    assert [row["user_content"] for row in stage_c.published] == [QUESTION]
    assert stage_c.calls == [
        "recover",
        "retrieve",
        "prompt",
        "start",
        "mark",
        "publish",
    ]
    if contextualizer is not None:
        expected = {"owner_id": 1, "request_id": 2, "question": QUESTION}
        assert contextualizer.calls == [(stage_c.db, expected, False)]


def test_the_contextualizer_defaults_to_none(stage_c):
    parameter = inspect.signature(run_chat_pipeline).parameters["contextualizer"]
    assert parameter.default is None
    assert parameter.kind is inspect.Parameter.KEYWORD_ONLY


@pytest.mark.parametrize("reason", STOP_REASONS, ids=lambda r: r.name)
def test_every_stop_reason_ends_before_preparation(stage_c, reason):
    decision = stop(reason)
    expected = {
        step.StopKind.NOT_FOUND: PipelineOutcome.NOT_FOUND,
        step.StopKind.FINALIZED: PipelineOutcome.REPLAYED_FAILURE,
        step.StopKind.RUNNING_ELSEWHERE: PipelineOutcome.IN_PROGRESS_ELSEWHERE,
        step.StopKind.HALTED: PipelineOutcome.STOPPED,
    }[decision.stop_kind]
    is_finalized = decision.stop_kind is step.StopKind.FINALIZED
    if is_finalized:
        stage_c.recoveries.append(
            RecoveryResult(RecoveryOutcome.REPLAY_FAILED, error_code=codes.NO_CONTEXT)
        )
    result = stage_c.run(Contextualizer(decision))
    assert result.outcome is expected
    assert stage_c.calls == ["recover"] * (2 if is_finalized else 1)
    stage_c.assert_nothing_after_recovery()
    assert stage_c.published == [] and stage_c.failed == []


STORED = SimpleNamespace(status="stored")


@pytest.mark.parametrize(
    ("recovered", "expected"),
    [
        (
            RecoveryResult(RecoveryOutcome.REPLAY_SUCCEEDED, request=STORED),
            pipeline.PipelineResult(PipelineOutcome.REPLAYED_SUCCESS, request=STORED),
        ),
        (
            RecoveryResult(
                RecoveryOutcome.REPLAY_FAILED,
                request=STORED,
                error_code=codes.NO_CONTEXT,
            ),
            pipeline.PipelineResult(
                PipelineOutcome.REPLAYED_FAILURE,
                request=STORED,
                error_code=codes.NO_CONTEXT,
            ),
        ),
        (
            RecoveryResult(RecoveryOutcome.FINALIZED, error_code=codes.INTERNAL_ERROR),
            pipeline.PipelineResult(
                PipelineOutcome.FAILED, error_code=codes.INTERNAL_ERROR
            ),
        ),
        (
            RecoveryResult(RecoveryOutcome.NOT_FOUND),
            pipeline.PipelineResult(PipelineOutcome.NOT_FOUND),
        ),
        (
            RecoveryResult(RecoveryOutcome.IN_PROGRESS_ELSEWHERE),
            pipeline.PipelineResult(PipelineOutcome.IN_PROGRESS_ELSEWHERE),
        ),
        (
            RecoveryResult(RecoveryOutcome.PROCEED),
            pipeline.PipelineResult(PipelineOutcome.INCONSISTENT),
        ),
        (
            RecoveryResult(RecoveryOutcome.INCONSISTENT),
            pipeline.PipelineResult(PipelineOutcome.INCONSISTENT),
        ),
    ],
    ids=lambda value: getattr(value.outcome, "name", None),
)
def test_a_finalized_decision_reports_only_what_recovery_says(
    stage_c, recovered, expected
):
    stage_c.recoveries.append(recovered)
    assert stage_c.run(Contextualizer(finalized())) == expected
    assert stage_c.calls == ["recover", "recover"]
    stage_c.assert_nothing_after_recovery()


def tampered(build, **changes):
    decision = build()
    for name, value in changes.items():
        object.__setattr__(decision, name, value)
    return decision


def tampered_rewrite(**changes):
    decision = use_rewrite()
    for name, value in changes.items():
        object.__setattr__(decision.rewrite, name, value)
    return decision


class TextSubclass(str):
    pass


# Enums of this file's own: the contract is the members' values, not their classes.
Action = Enum("Action", {"A": "use_original", "B": "use_rewrite", "C": "stop"})
Status = Enum("Status", {"A": "rewritten", "B": "unchanged"})
Kind = Enum(
    "Kind",
    {"A": "not_found", "B": "finalized", "C": "running_elsewhere", "D": "halted"},
)
Unknown = Enum("Unknown", {"A": "proceed"})
NotText = Enum("NotText", {"A": 1})
DECISION_FIELDS = ("action", "original_question", "rewrite", "stop_kind", "query")
REWRITE_FIELDS = ("status", "original_question", "query")


def shaped_original(**changes):
    values = {
        "action": Action.A,
        "original_question": QUESTION,
        "rewrite": None,
        "stop_kind": None,
        "query": QUESTION,
    }
    return SimpleNamespace(**{**values, **changes})


def shaped_rewrite(rewrite_changes=None, **changes):
    rewrite = {"status": Status.A, "original_question": QUESTION, "query": REWRITE}
    rewrite.update(rewrite_changes or {})
    values = {
        "action": Action.B,
        "original_question": None,
        "rewrite": SimpleNamespace(**rewrite),
        "stop_kind": None,
        "query": rewrite["query"],
    }
    return SimpleNamespace(**{**values, **changes})


def shaped_stop(**changes):
    values = {
        "action": Action.C,
        "original_question": None,
        "rewrite": None,
        "stop_kind": Kind.D,
        "query": None,
    }
    return SimpleNamespace(**{**values, **changes})


def without(decision, name):
    delattr(decision, name)
    return decision


def without_rewrite_field(name):
    decision = shaped_rewrite()
    delattr(decision.rewrite, name)
    return decision


class FailingQuery:
    action = Action.A
    original_question = QUESTION
    rewrite = None
    stop_kind = None

    @property
    def query(self):
        raise RuntimeError(SECRET_EXC)


INVALID_DECISIONS = {
    "none": lambda: None,
    "text": lambda: "use_original",
    "mapping": lambda: vars(shaped_original()),
    "empty_object": lambda: SimpleNamespace(),
    "failing_attribute": FailingQuery,
    # action
    "action_none": lambda: shaped_original(action=None),
    "action_text": lambda: shaped_original(action="use_original"),
    "action_unknown": lambda: shaped_original(action=Unknown.A),
    "action_not_text": lambda: shaped_original(action=NotText.A),
    "real_action_text": lambda: tampered(use_original, action="use_original"),
    # USE_ORIGINAL
    "original_missing": lambda: tampered(use_original, original_question=None),
    "original_empty": lambda: shaped_original(original_question="", query=""),
    "original_subclass": lambda: shaped_original(
        original_question=TextSubclass(QUESTION)
    ),
    "original_of_another_question": lambda: use_original("Another question?"),
    "original_query_missing": lambda: shaped_original(query=None),
    "original_query_differs": lambda: shaped_original(query=REWRITE),
    "original_query_subclass": lambda: shaped_original(query=TextSubclass(QUESTION)),
    "original_with_rewrite": lambda: shaped_original(rewrite=shaped_rewrite().rewrite),
    "original_with_stop_kind": lambda: shaped_original(stop_kind=Kind.D),
    # USE_REWRITE
    "rewrite_missing": lambda: shaped_rewrite(rewrite=None),
    "rewrite_with_original": lambda: shaped_rewrite(original_question=QUESTION),
    "rewrite_with_stop_kind": lambda: shaped_rewrite(stop_kind=Kind.D),
    "rewrite_of_another_question": lambda: use_rewrite("Another question?"),
    "rewrite_source_missing": lambda: shaped_rewrite({"original_question": None}),
    "rewrite_status_none": lambda: shaped_rewrite({"status": None}),
    "rewrite_status_text": lambda: shaped_rewrite({"status": "rewritten"}),
    "rewrite_not_rewritten": lambda: shaped_rewrite({"status": Status.B}),
    "real_rewrite_not_rewritten": lambda: tampered_rewrite(
        status=ContextStatus.UNCHANGED
    ),
    "rewrite_query_none": lambda: shaped_rewrite({"query": None}),
    "rewrite_query_empty": lambda: shaped_rewrite({"query": ""}),
    "rewrite_query_blank": lambda: shaped_rewrite({"query": " \n\t"}),
    "rewrite_query_nul": lambda: shaped_rewrite({"query": "bad \x00 nul"}),
    "rewrite_query_surrogate": lambda: shaped_rewrite({"query": "bad \ud800"}),
    "rewrite_query_bytes": lambda: shaped_rewrite({"query": REWRITE.encode()}),
    "rewrite_query_is_the_original": lambda: shaped_rewrite({"query": QUESTION}),
    "decision_query_none": lambda: shaped_rewrite(query=None),
    "decision_query_is_the_original": lambda: shaped_rewrite(query=QUESTION),
    "decision_query_differs": lambda: shaped_rewrite(query="Something else?"),
    "decision_query_subclass": lambda: shaped_rewrite(query=TextSubclass(REWRITE)),
    # STOP
    "stop_kind_none": lambda: shaped_stop(stop_kind=None),
    "stop_kind_text": lambda: shaped_stop(stop_kind="halted"),
    "stop_kind_unknown": lambda: shaped_stop(stop_kind=Unknown.A),
    "stop_with_original": lambda: shaped_stop(original_question=QUESTION),
    "stop_with_rewrite": lambda: shaped_stop(rewrite=shaped_rewrite().rewrite),
    "stop_with_query": lambda: shaped_stop(query=QUESTION),
    # every required attribute, for every action
    **{
        f"{build.__name__}_without_{name}": (
            lambda build=build, name=name: without(build(), name)
        )
        for build in (shaped_original, shaped_rewrite, shaped_stop)
        for name in DECISION_FIELDS
    },
    **{
        f"rewrite_object_without_{name}": (
            lambda name=name: without_rewrite_field(name)
        )
        for name in REWRITE_FIELDS
    },
}


@pytest.mark.parametrize("name", INVALID_DECISIONS)
def test_an_invalid_decision_fails_closed(stage_c, caplog, name):
    contextualizer = Contextualizer(INVALID_DECISIONS[name]())
    result = stage_c.run(contextualizer)
    assert result == pipeline.PipelineResult(PipelineOutcome.INCONSISTENT)
    assert stage_c.calls == ["recover"]
    stage_c.assert_nothing_after_recovery()
    assert stage_c.published == [] and stage_c.failed == []
    assert len(contextualizer.calls) == 1
    for secret in (QUESTION, REWRITE, SECRET_EXC):
        assert secret not in caplog.text


@pytest.mark.parametrize(
    ("build", "outcome", "queries"),
    [
        (shaped_original, PipelineOutcome.ANSWERED, [QUESTION]),
        (shaped_rewrite, PipelineOutcome.ANSWERED, [REWRITE]),
        (shaped_stop, PipelineOutcome.STOPPED, []),
        (
            lambda: shaped_stop(stop_kind=Kind.A),
            PipelineOutcome.NOT_FOUND,
            [],
        ),
        (
            lambda: shaped_stop(stop_kind=Kind.C),
            PipelineOutcome.IN_PROGRESS_ELSEWHERE,
            [],
        ),
    ],
    ids=["use_original", "use_rewrite", "halted", "not_found", "running_elsewhere"],
)
def test_any_object_that_satisfies_the_contract_is_accepted(
    stage_c, build, outcome, queries
):
    assert stage_c.run(Contextualizer(build())).outcome is outcome
    assert stage_c.embedder.calls == stage_c.prompted == queries


def test_a_conforming_finalized_decision_runs_recovery_again(stage_c):
    stage_c.recoveries.append(RecoveryResult(RecoveryOutcome.PROCEED))
    result = stage_c.run(Contextualizer(shaped_stop(stop_kind=Kind.B)))
    assert result.outcome is PipelineOutcome.INCONSISTENT
    assert stage_c.calls == ["recover", "recover"]
    stage_c.assert_nothing_after_recovery()


def test_the_step_and_the_pipeline_share_one_vocabulary(stage_c):
    # Drift guard: a value added or renamed in the step must be decided on in the pipeline.
    assert {member.value for member in step.ContextAction} == {
        pipeline._USE_ORIGINAL,
        pipeline._USE_REWRITE,
        pipeline._STOP,
    }
    assert {member.value for member in step.StopKind} == {
        pipeline._STOP_FINALIZED,
        pipeline._STOP_NOT_FOUND,
        pipeline._STOP_RUNNING_ELSEWHERE,
        pipeline._STOP_HALTED,
    }
    assert ContextStatus.REWRITTEN.value == pipeline._REWRITTEN


def test_a_contextualizer_error_propagates_and_nothing_goes_on(stage_c):
    def explode(db):
        raise RuntimeError(SECRET_EXC)

    with pytest.raises(RuntimeError):
        stage_c.run(Contextualizer(use_original(), effect=explode))
    stage_c.assert_nothing_after_recovery()
    assert stage_c.failed == []


@pytest.mark.parametrize(
    "terminal",
    [outcome for outcome in RecoveryOutcome if outcome is not RecoveryOutcome.PROCEED],
    ids=lambda o: o.name,
)
def test_a_request_recovery_ends_is_never_contextualized(stage_c, terminal):
    stage_c.recoveries = [RecoveryResult(terminal)]
    contextualizer = Contextualizer(use_original())
    stage_c.run(contextualizer)
    assert contextualizer.calls == []
    stage_c.assert_nothing_after_recovery()


def test_an_unstorable_question_is_not_contextualized(stage_c):
    contextualizer = Contextualizer(use_original())
    result = stage_c.run(contextualizer, question="   ")
    assert contextualizer.calls == []
    assert result.outcome is PipelineOutcome.FAILED
    assert result.failure_kind is FailureKind.INVALID_INPUT
    assert stage_c.calls == ["recover", "fail"]


def test_a_rewrite_that_finds_no_context_is_not_retried_with_the_original(
    stage_c, monkeypatch
):
    def nothing_usable(question, chunks):
        stage_c.prompted.append(question)
        raise pipeline.NoUsableContextError("none")

    monkeypatch.setattr(pipeline, "build_prompt", nothing_usable)
    result = stage_c.run(Contextualizer(use_rewrite()))
    assert result.error_code == codes.NO_CONTEXT
    assert stage_c.embedder.calls == stage_c.prompted == [REWRITE]
    assert stage_c.provider.calls == []


def test_a_429_retry_does_not_contextualize_again(stage_c, monkeypatch):
    monkeypatch.setattr(
        pipeline, "mark_rate_limited", lambda *a: TransitionOutcome.APPLIED
    )
    stage_c.provider = ScriptedProvider(
        [rate_limited(0), completed("An answer.", USAGE)]
    )
    contextualizer = Contextualizer(use_rewrite())
    assert stage_c.run(contextualizer).outcome is PipelineOutcome.ANSWERED
    assert len(contextualizer.calls) == 1
    assert [user for _, user in stage_c.provider.calls] == [REWRITE, REWRITE]


def test_the_contextualizer_is_not_called_inside_a_transaction(stage_c):
    def leave_open(db, owner_id, request_id):
        stage_c.db.open = True
        return RecoveryResult(RecoveryOutcome.PROCEED)

    contextualizer = Contextualizer(use_original())
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(pipeline, "recover_request", leave_open)
        result = stage_c.run(contextualizer)
    assert result.outcome is PipelineOutcome.STOPPED
    assert contextualizer.calls == []
    assert stage_c.db.open and stage_c.db.rollbacks == 0  # nothing discarded
    stage_c.assert_nothing_after_recovery()


def test_a_transaction_the_contextualizer_leaves_open_stops_the_request(stage_c):
    def open_one(db):
        db.open = True

    result = stage_c.run(Contextualizer(use_original(), effect=open_one))
    assert result.outcome is PipelineOutcome.STOPPED
    assert stage_c.db.rollbacks == 1 and not stage_c.db.open
    stage_c.assert_nothing_after_recovery()


def test_a_contextualizer_that_raises_in_a_transaction_has_it_rolled_back(stage_c):
    error = RuntimeError(SECRET_EXC)

    def open_then_raise(db):
        db.execute(sql_text("SELECT 1"))
        assert db.in_transaction()
        raise error

    engine = create_engine("sqlite://")
    with Session(engine) as db:
        with pytest.raises(RuntimeError) as caught:
            stage_c.run(Contextualizer(use_original(), effect=open_then_raise), db=db)
        assert caught.value is error
        assert not db.in_transaction()
    engine.dispose()
    stage_c.assert_nothing_after_recovery()
    assert stage_c.failed == []


def test_a_caller_transaction_is_refused_and_its_work_kept(stage_c):
    engine = create_engine("sqlite://")
    contextualizer = Contextualizer(use_original())
    with Session(engine) as db:
        db.execute(sql_text("CREATE TABLE work (n INTEGER)"))
        db.execute(sql_text("INSERT INTO work VALUES (1)"))
        with pytest.raises(PipelineArgumentError):
            stage_c.run(contextualizer, db=db)
        assert db.in_transaction()
        assert db.execute(sql_text("SELECT n FROM work")).scalar_one() == 1
    engine.dispose()
    assert contextualizer.calls == [] and stage_c.calls == []


def imported_names(path):
    for node in ast.walk(ast.parse(path.read_text(encoding="utf-8-sig"))):
        if isinstance(node, ast.Import):
            yield from (alias.name for alias in node.names)
        elif isinstance(node, ast.ImportFrom):
            yield node.module or ""
            yield from (f"{node.module}.{alias.name}" for alias in node.names)


# The boundary: the pipeline owns the decision contract and depends on no contextualization
# module, whether by import statement or by looking one up while running.
DYNAMIC_LOOKUPS = {
    "__import__",
    "import_module",
    "importlib",
    "modules",
    "sys",
    "globals",
    "eval",
    "exec",
}


def boundary_violations(source):
    found = []
    for node in ast.walk(ast.parse(source)):
        if isinstance(node, ast.Import):
            names = [alias.name for alias in node.names]
        elif isinstance(node, ast.ImportFrom):
            names = [node.module or ""]
            names += [f"{node.module}.{alias.name}" for alias in node.names]
        else:
            names = []
        found += [n for n in names if n.startswith(CONTEXT_MODULES)]
        found += [n for n in names if n.split(".")[0] in DYNAMIC_LOOKUPS]
        if isinstance(node, ast.Name) and node.id in DYNAMIC_LOOKUPS:
            found.append(node.id)
        if isinstance(node, ast.Attribute) and node.attr in DYNAMIC_LOOKUPS:
            found.append(node.attr)
        # A module path held as text is how a lookup by name would be written.
        if isinstance(node, ast.Constant) and isinstance(node.value, str):
            found += [m for m in CONTEXT_MODULES if node.value.strip() == m]
    return found


@pytest.mark.parametrize(
    "source",
    [
        "import app.rag.chat_contextualization_step",
        "from app.rag import chat_contextualize",
        "def f():\n    from app.rag.chat_history import HistoryTurn",
        "import sys\nsys.modules.get('x')",
        "from sys import modules",
        "import importlib",
        "__import__('x')",
        "NAME = 'app.rag.chat_contextualization_step'",
    ],
)
def test_the_boundary_check_sees_each_kind_of_dependency(stage_c, source):
    assert boundary_violations(source)


def test_the_pipeline_has_no_contextualization_dependency(stage_c):
    path = Path(pipeline.__file__)
    assert boundary_violations(path.read_text(encoding="utf-8-sig")) == []
    program = (
        "import sys, app.rag.chat_pipeline;"
        f"print([m for m in {CONTEXT_MODULES!r} if m in sys.modules])"
    )
    done = subprocess.run(
        [sys.executable, "-c", program],
        cwd=APP_ROOT.parent,
        env=os.environ.copy(),
        capture_output=True,
        text=True,
        check=True,
    )
    assert done.stdout.strip() == "[]"


def pipeline_calls(relative):
    tree = ast.parse((APP_ROOT / relative).read_text(encoding="utf-8-sig"))
    return [
        node
        for node in ast.walk(tree)
        if isinstance(node, ast.Call)
        and getattr(node.func, "id", getattr(node.func, "attr", None))
        == "run_chat_pipeline"
    ]


def imports_no_contextualization(relative):
    names = imported_names(APP_ROOT / relative)
    return not [name for name in names if name.startswith(CONTEXT_MODULES)]


def test_the_smoke_cli_passes_no_contextualizer(stage_c):
    calls = pipeline_calls("rag/chat_smoke_cli.py")
    assert calls
    for call in calls:
        keywords = [keyword.arg for keyword in call.keywords]
        # None would be a ** expansion, which could carry one unseen.
        assert None not in keywords and "contextualizer" not in keywords
    assert imports_no_contextualization("rag/chat_smoke_cli.py")


def test_the_api_passes_only_its_dependencys_contextualizer(stage_c):
    (call,) = pipeline_calls("api/chat.py")
    keywords = {keyword.arg: keyword.value for keyword in call.keywords}
    assert None not in keywords
    value = keywords["contextualizer"]
    assert isinstance(value, ast.Name) and value.id == "contextualizer"
    # The route builds nothing itself: app/api/chat_deps.py decides.
    assert imports_no_contextualization("api/chat.py")


# ------------------------------------------- the real contextualization step, real database


class RewritingProvider(ScriptedProvider):
    """A ``ScriptedProvider`` that also answers, and records, every rewrite call."""

    def __init__(self, rewrite_result, script):
        super().__init__(script)
        self._rewrite_result = rewrite_result
        self.rewrite_calls = []

    def rewrite(self, system_message, user_message, *, max_completion_tokens):
        self.rewrite_calls.append((system_message, user_message))
        return self._rewrite_result


def test_a_halted_rewrite_recovers_on_the_same_key_with_the_original_question(
    owner, world, monkeypatch, caplog
):
    follow_up = "And what does the next one say?"

    def register(key, question_hash, conversation_id):
        with SessionLocal() as db:
            return register_request(
                db, owner, key, question_hash, conversation_id=conversation_id
            )

    # A first exchange, published by the pipeline itself, gives the follow-up its history.
    first = register("first-key", "a" * 64, None)
    published = run(
        owner, first.request_id, ScriptedProvider([completed("First answer.", USAGE)])
    )
    assert published.outcome is PipelineOutcome.ANSWERED
    conversation_id = published.published.conversation_id

    # Activation is patched open for this test only.
    monkeypatch.setattr(chat_config, "CONTEXTUALIZATION_ACTIVATION_APPROVED", True)
    settings = ChatSettings(
        groq_api_key=SecretStr("not-a-real-key"),
        daily_token_limit=10_000_000,
        model="m",
        contextualization_enabled=True,
    )
    provider = RewritingProvider(
        completed("What does chunk number 1 say?", USAGE),
        [completed("Second answer.", USAGE)],
    )
    contextualizer = step.ContextualizationStep(provider, settings)
    embedder = FakeEmbedder()
    registered = register("follow-up-key", "b" * 64, conversation_id)
    assert registered.outcome is RegistrationOutcome.CREATED
    rid = registered.request_id

    def ask():
        return run(
            owner,
            rid,
            provider,
            embedder,
            question=follow_up,
            settings=settings,
            contextualizer=contextualizer,
        )

    def retry_with_the_same_key():
        again = register("follow-up-key", "b" * 64, conversation_id)
        assert again.outcome is RegistrationOutcome.IN_PROGRESS_REPLAY
        assert again.request_id == rid
        return ask()

    def attempts():
        return rows(
            "SELECT id, purpose, status, reserved_tokens, charged_tokens, llm_started_at"
            " FROM chat_request_attempts WHERE request_id = :r ORDER BY attempt_number",
            r=rid,
        )

    # 1. The provider answers the rewrite, but settling it fails: the step halts.
    def broken_settlement(*args, **kwargs):
        raise RuntimeError(SECRET_EXC)

    with monkeypatch.context() as patched:
        patched.setattr(step, "settle_rewrite", broken_settlement)
        halted = ask()
    assert halted.outcome is PipelineOutcome.STOPPED
    assert map_pipeline_outcome(halted.outcome).status_code == 500
    assert request_row(rid).status == "in_progress"
    (rewrite,) = attempts()
    assert (rewrite.purpose, rewrite.status) == ("rewrite", "running")
    assert rewrite.llm_started_at is not None and rewrite.charged_tokens is None
    assert len(provider.rewrite_calls) == 1
    assert QUESTION in provider.rewrite_calls[0][1]  # planned from the real history
    assert provider.calls == [] and embedder.calls == []

    # 2. While the lease is live the same key is only told the request is in progress.
    before = snapshot()
    waiting = retry_with_the_same_key()
    assert waiting.outcome is PipelineOutcome.IN_PROGRESS_ELSEWHERE
    assert map_pipeline_outcome(waiting.outcome).status_code == 409
    assert snapshot() == before
    assert len(provider.rewrite_calls) == 1
    assert provider.calls == [] and embedder.calls == []

    # 3. After expiry recovery settles the rewrite; generation uses the original question.
    expire_lease(rewrite.id)
    caplog.clear()
    with caplog.at_level(logging.INFO, logger=step.__name__):
        answered = retry_with_the_same_key()
    assert answered.outcome is PipelineOutcome.ANSWERED
    assert "outcome=REWRITE_ALREADY_ATTEMPTED" in caplog.text
    assert SECRET_EXC not in caplog.text
    assert len(provider.rewrite_calls) == 1  # no second rewrite
    assert embedder.calls == [follow_up]
    assert len(provider.calls) == 1 and follow_up in provider.calls[0][1]
    settled, generation = attempts()
    assert (settled.purpose, settled.status) == ("rewrite", "uncertain")
    assert settled.charged_tokens == settled.reserved_tokens
    assert (generation.purpose, generation.status) == ("generation", "succeeded")
    assert request_row(rid).status == "succeeded"
    asked = rows(
        "SELECT content FROM messages WHERE conversation_id = :c AND role = 'user'"
        " ORDER BY seq",
        c=conversation_id,
    )
    assert [row.content for row in asked] == [QUESTION, follow_up]
