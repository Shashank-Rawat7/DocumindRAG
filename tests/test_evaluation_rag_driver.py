"""C11.2: the offline run driver through the real chat pipeline and the isolated test database.

Everything runs against ``documind_test`` (see tests/conftest.py) with a scripted provider and a fake
embedder: no network, no Groq client, never ``documind_db``.
"""
from __future__ import annotations

import contextlib
import dataclasses
import hashlib
import json
from types import SimpleNamespace

import numpy as np
import pytest
from pydantic import SecretStr
from sqlalchemy import create_engine
from sqlalchemy.orm import Session

from app.core.chat_config import ChatSettings
from app.core.database import SessionLocal
from app.rag.chat_provider import (
    ProviderUsage,
    completed,
    rate_limited,
    rejected,
    unusable,
)
from app.rag.evaluation.rag_capture import EvidenceError, EvidenceFiles, sha256_text
from app.rag.evaluation.rag_driver import (
    AbstentionAnnotation,
    DriverError,
    EvalQuestion,
    ReconciliationError,
    RunDriver,
    idempotency_key,
)
from app.rag.evaluation.rag_report import (
    AbstentionClass,
    AttemptStatus,
    CaptureStatus,
    LedgerStatus,
    OutcomeCategory,
    PipelineOutcome,
    ResultKind,
    ScriptProfile,
    Section,
)
from tests.chat_fakes import ScriptedProvider
from tests.chat_pipeline_db import execute, expire_lease, make_user, rows

SETTINGS = ChatSettings(groq_api_key=SecretStr("not-a-real-key"), daily_token_limit=10_000_000, model="m")
USAGE = ProviderUsage(prompt_tokens=50, completion_tokens=20)
QUESTION = "What does chunk number 0 say?"


def vec(*hot):
    v = np.zeros(384, dtype=np.float32)
    for index in hot:
        v[index] = 1.0
    return v


class FakeEmbedder:
    embedding_id = "emb"

    def __init__(self, vectors=None):
        self.calls = 0
        self._vectors = vectors  # one vector per call, the last one repeating

    def embed_query(self, text):
        self.calls += 1
        if self._vectors is None:
            return vec(0)
        return self._vectors[min(self.calls, len(self._vectors)) - 1]


def make_world(owner, texts=("chunk number 0", "chunk number 1", "chunk number 2")):
    document = execute(
        "INSERT INTO documents (filename, owner_id, source_version, source_sha256, indexing_status,"
        " indexed_source_version, indexed_signature, indexed_embedding_id, indexed_at)"
        " VALUES ('d.txt', :o, 1, :s, 'indexed', 1, 'sig', 'emb', now()) RETURNING id", o=owner, s="b" * 64,
    ).scalar_one()
    ids = []
    for i, text in enumerate(texts):
        values = [0.0] * 384
        values[0], values[1] = 1.0, 0.1 * i
        ids.append(execute(
            "INSERT INTO document_chunks (document_id, chunk_index, start_offset, end_offset, text, span_sha256,"
            " embedding) VALUES (:d, :i, :s, :e, :t, :h, CAST(:v AS vector)) RETURNING id",
            d=document, i=i, s=i * 100, e=i * 100 + len(text), t=text,
            h=hashlib.sha256(text.encode()).hexdigest(), v="[" + ",".join(map(str, values)) + "]").scalar_one())
    return document, ids


def annotate(text, citation_count):
    return AbstentionAnnotation(AbstentionClass.NONE, False, (), ScriptProfile.LATIN)


@pytest.fixture
def world():
    owner = make_user("eval@example.com")
    document, ids = make_world(owner)
    return owner, document, ids


def question(qid="q1", section=Section.ANSWERABLE, text=QUESTION):
    return EvalQuestion(qid, section, text, "en")


def make_driver(tmp_path, world, script, *, embedder=None, call_cap=48, sleeps=None, on_call=None, run_id="r1",
                **extra):
    owner, document, _ = world
    inner = ScriptedProvider(script, on_call=on_call)
    driver = RunDriver(
        session_factory=SessionLocal, owner_id=owner, inner_provider=inner, embedder=embedder or FakeEmbedder(),
        settings=SETTINGS, evidence_dir=tmp_path / "evidence", run_id=run_id, corpus_keys={document: "doc-a"},
        annotate=extra.pop("annotate", annotate), sleep=(sleeps.append if sleeps is not None else (lambda s: None)), call_cap=call_cap,
        **extra)
    return driver, inner


# ---------------------------------------------------------------- the happy path


def test_published_answer_is_captured_with_verified_context_and_identity(tmp_path, world):
    _, document, ids = world
    raw = "Chunk zero says so [1] and also [9]."
    driver, inner = make_driver(tmp_path, world, [completed(raw, USAGE)])
    result = driver.run([question()])
    (record,) = result.questions
    assert result.stop_reason == "completed" and not result.unreconciled and not result.not_run
    assert record.pipeline_outcome is PipelineOutcome.ANSWERED
    assert record.outcome_category is OutcomeCategory.O1_PUBLISHED
    assert record.final_attempt_status is AttemptStatus.SUCCEEDED
    # the answer is published exactly as generated: the invalid [9] marker stays and is only counted
    assert record.raw_answer_sha256 == sha256_text(raw)
    assert record.published_answer_sha256 == record.raw_answer_sha256 and record.invalid_marker_count == 1
    # the prompt captured for the provider is the prompt the pipeline built
    assert driver.evidence.read_prompts("q1")[1] == inner.calls[0]
    assert record.provider_calls[0].system_sha256 == sha256_text(inner.calls[0][0])
    # context identity is verified byte for byte and matches the persisted citation
    assert record.capture.status is CaptureStatus.VERIFIED and record.capture.rebuilt_equals_captured is True
    assert [s.chunk_id for s in record.capture.sources] == ids
    assert {s.corpus_key for s in record.capture.sources} == {"doc-a"}
    assert record.capture.sources[0].document_id == document
    (citation,) = record.citations
    assert citation.matches(record.capture.sources[0]) and record.citation_violations == 0
    assert (record.ledger_status, record.db_started_attempts, record.interrupted) == (LedgerStatus.MATCH, 1, False)
    assert record.abstention_class is AbstentionClass.NONE
    assert record.idempotency_key == idempotency_key("r1", "q1")


def test_evidence_files_hold_prompts_and_raw_answers_outside_the_report(tmp_path, world):
    driver, _ = make_driver(tmp_path, world, [completed("only [1]", USAGE)])
    driver.run([question()])
    assert driver.evidence.read_raw_answers("q1") == {1: "only [1]"}
    assert sorted(p.name for p in (tmp_path / "evidence").iterdir()) == [
        "journal.jsonl", "prompts.jsonl", "raw_answers.jsonl"]


# ---------------------------------------------------------------- provider outcomes through the pipeline


def test_rate_limit_then_success_reuses_the_prompt_and_records_the_sleep(tmp_path, world):
    sleeps = []
    driver, inner = make_driver(tmp_path, world, [rate_limited(1500), completed("ok [1]", USAGE)], sleeps=sleeps)
    (record,) = driver.run([question()]).questions
    assert sleeps == [1.5] and record.retry_sleep_ms == 1500
    first, second = record.provider_calls
    assert (first.result_kind, first.retry_after_ms, second.result_kind) == (
        ResultKind.RATE_LIMITED, 1500, ResultKind.COMPLETED)
    assert (first.system_sha256, first.user_sha256) == (second.system_sha256, second.user_sha256)
    assert inner.calls[0] == inner.calls[1]
    assert [a.status for a in record.attempts] == [AttemptStatus.RATE_LIMITED, AttemptStatus.SUCCEEDED]
    assert record.outcome_category is OutcomeCategory.O1_PUBLISHED and record.ledger_status is LedgerStatus.MATCH


def test_a_second_rate_limit_is_terminal_and_never_retried_again(tmp_path, world):
    driver, inner = make_driver(tmp_path, world, [rate_limited(10), rate_limited(10)])
    (record,) = driver.run([question()]).questions
    assert len(inner.calls) == 2 and len(record.provider_calls) == 2
    assert record.outcome_category is OutcomeCategory.O2_FAILED_NOT_GENERATED
    assert record.published_answer_sha256 is None and record.abstention_class is None
    assert record.capture.status is CaptureStatus.VERIFIED  # the context was supplied even though nothing generated


def test_rejection_is_not_generated_and_charges_nothing(tmp_path, world):
    driver, _ = make_driver(tmp_path, world, [rejected()])
    (record,) = driver.run([question()]).questions
    assert record.outcome_category is OutcomeCategory.O2_FAILED_NOT_GENERATED
    assert record.final_attempt_status is AttemptStatus.REJECTED and record.attempts[0].charged_tokens == 0


def test_unusable_with_usage_is_generated_but_unpublished(tmp_path, world):
    driver, _ = make_driver(tmp_path, world, [unusable(USAGE)])
    (record,) = driver.run([question()]).questions
    assert record.outcome_category is OutcomeCategory.O3_FAILED_GENERATED_UNPUBLISHED
    assert record.error_code == "invalid_response" and record.attempts[0].charged_tokens == 70
    assert record.raw_answer_sha256 is None  # an unusable result has no answer


def test_an_answer_of_only_invalid_markers_keeps_the_raw_answer_but_publishes_nothing(tmp_path, world):
    driver, _ = make_driver(tmp_path, world, [completed("[9]", USAGE)])
    (record,) = driver.run([question()]).questions
    assert record.outcome_category is OutcomeCategory.O3_FAILED_GENERATED_UNPUBLISHED
    assert record.raw_answer_sha256 == sha256_text("[9]") and record.published_answer_sha256 is None
    assert record.citations == () and record.invalid_marker_count == 0


def test_provider_exception_settles_uncertain_with_its_class_recorded(tmp_path, world):
    driver, _ = make_driver(tmp_path, world, [RuntimeError("EXCEPTION-TEXT-MUST-NOT-LEAK")])
    (record,) = driver.run([question()]).questions
    assert record.outcome_category is OutcomeCategory.O4_UNCERTAIN
    (call,) = record.provider_calls
    assert (call.result_kind, call.raised_class, call.error_code) == (ResultKind.RAISED, "RuntimeError", None)
    assert record.attempts[0].error_code == "internal_error"
    assert "EXCEPTION-TEXT-MUST-NOT-LEAK" not in (tmp_path / "evidence" / "journal.jsonl").read_text()


def test_unpublished_and_published_records_carry_the_abstention_hook_only_when_published(tmp_path, world):
    seen = []

    def spy(*args):
        seen.append(args)  # exactly (published text, persisted citation count): nothing else is passed
        return AbstentionAnnotation(AbstentionClass.NONE, False, (), ScriptProfile.LATIN)

    owner, document, _ = world
    driver = RunDriver(session_factory=SessionLocal, owner_id=owner,
                       inner_provider=ScriptedProvider([completed("a [1]", USAGE), rejected()]),
                       embedder=FakeEmbedder(), settings=SETTINGS, evidence_dir=tmp_path / "e", run_id="r1",
                       corpus_keys={document: "d"}, annotate=spy, sleep=lambda s: None)
    result = driver.run([question("q1", Section.UNANSWERABLE), question("q2")])
    assert seen == [("a [1]", 1)] and len(result.questions) == 2


@pytest.mark.parametrize("raw,count", [("Chunk zero says so [1] and also [9].", 1), ("Nothing is cited here.", 0)])
def test_the_hook_receives_the_persisted_citation_count(tmp_path, world, raw, count):
    seen = []

    def spy(text, citation_count):
        seen.append((text, citation_count))
        return annotate(text, citation_count)

    driver, _ = make_driver(tmp_path, world, [completed(raw, USAGE)], annotate=spy)
    (record,) = driver.run([question()]).questions
    assert len(record.citations) == count
    assert seen == [(record_text(driver, record), count)]


def record_text(driver, record):
    """The published text is the one whose hash the record carries (the answer as generated)."""
    for candidate in ("Chunk zero says so [1] and also [9].", "Nothing is cited here."):
        if sha256_text(candidate) == record.published_answer_sha256:
            return candidate
    raise AssertionError("unexpected published answer")


# ---------------------------------------------------------------- reconstruction


def test_a_prompt_that_cannot_be_rebuilt_identically_is_never_marked_verified(tmp_path, world):
    # the rebuild embeds the question again; a different vector ranks the chunks differently
    embedder = FakeEmbedder([vec(0), vec(1)])
    driver, _ = make_driver(tmp_path, world, [completed("a [1]", USAGE)], embedder=embedder)
    (record,) = driver.run([question()]).questions
    assert record.capture.status is CaptureStatus.UNVERIFIED_MISMATCH
    assert record.capture.rebuilt_equals_captured is False and record.capture.sources == ()
    assert record.citation_violations == 0 and record.invalid_marker_count == 0  # nothing is judged on unverified context
    assert record.outcome_category is OutcomeCategory.O1_PUBLISHED


def test_identical_rendered_text_makes_the_context_identity_ambiguous(tmp_path):
    owner = make_user("amb@example.com")
    document, _ = make_world(owner, texts=("same text", "same text", "other"))
    driver, _ = make_driver(tmp_path, (owner, document, None), [completed("a [1]", USAGE)])
    (record,) = driver.run([question()]).questions
    assert record.capture.status is CaptureStatus.UNVERIFIED_AMBIGUOUS and record.capture.identity_ambiguous


def test_a_missing_corpus_key_or_captured_prompt_is_lost_not_guessed(tmp_path, world):
    driver, _ = make_driver(tmp_path, world, [completed("a [1]", USAGE)])
    driver._corpus_keys = {}
    (record,) = driver.run([question()]).questions
    assert record.capture.status is CaptureStatus.UNVERIFIED_LOST and record.capture.sources == ()
    driver.close()
    (tmp_path / "evidence" / "prompts.jsonl").unlink()  # the captured prompt is gone: a resume cannot verify
    again, _ = make_driver(tmp_path, world, [])
    (record2,) = again.run([question()]).questions
    assert record2.capture.status is CaptureStatus.UNVERIFIED_LOST


def test_question_without_a_provider_call_has_no_context_supplied(tmp_path):
    owner = make_user("empty@example.com")  # no documents: retrieval finds nothing
    inner = ScriptedProvider([])
    driver = RunDriver(session_factory=SessionLocal, owner_id=owner, inner_provider=inner,
                       embedder=FakeEmbedder(), settings=SETTINGS, evidence_dir=tmp_path / "e", run_id="r1",
                       corpus_keys={}, annotate=annotate, sleep=lambda s: None)
    result = driver.run([question(), question("q2")])
    (record,) = result.questions
    assert record.capture.status is CaptureStatus.NO_CONTEXT_SUPPLIED and record.provider_calls == ()
    assert record.error_code == "no_context" and inner.calls == []
    # C11.1 derives O5 for a failure that never created an attempt; the default run therefore stops on it
    assert record.attempts == () and record.outcome_category is OutcomeCategory.O5_ANOMALY
    assert result.stop_reason == "harness_anomaly" and result.not_run == ("q2",)


# ---------------------------------------------------------------- journal <-> database reconciliation


def test_resuming_a_finished_run_rebuilds_records_without_new_calls(tmp_path, world):
    driver, _ = make_driver(tmp_path, world, [completed("a [1]", USAGE)])
    (first,) = driver.run([question()]).questions
    driver.close()
    again, inner = make_driver(tmp_path, world, [])  # an empty script fails the test on any provider call
    result = again.run([question()])
    assert result.questions == (first,) and inner.calls == [] and result.calls_started == 1


def test_a_deleted_attempt_row_is_reported_unreconciled_and_stops_the_run(tmp_path, world):
    driver, _ = make_driver(tmp_path, world, [completed("a [1]", USAGE)])
    driver.run([question()])
    driver.close()
    execute("DELETE FROM chat_request_attempts")  # the database no longer holds what the journal recorded
    again, _ = make_driver(tmp_path, world, [])
    result = again.run([question("q1"), question("q2")])
    assert result.questions == () and result.unreconciled == {"q1": "invocation_without_attempt"}
    assert result.stop_reason == "unreconciled" and result.not_run == ("q2",)


def test_attempt_that_disagrees_with_the_journal_is_unreconciled(tmp_path, world):
    driver, _ = make_driver(tmp_path, world, [completed("a [1]", USAGE)])
    driver.run([question()])
    driver.close()
    execute("UPDATE chat_request_attempts SET prompt_tokens=51, charged_tokens=71")
    again, _ = make_driver(tmp_path, world, [])
    result = again.run([question()])
    assert result.unreconciled == {"q1": "schema_call_attempt_mismatch"}


@pytest.mark.parametrize(
    "statement",
    [
        "UPDATE chat_request_attempts SET purpose = 'rewrite'",
        ("INSERT INTO chat_request_attempts (request_id, attempt_number, purpose, status, reserved_tokens,"
         " prompt_tokens, completion_tokens, charged_tokens, llm_started_at, finished_at)"
         " SELECT request_id, 2, 'rewrite', status, reserved_tokens, prompt_tokens, completion_tokens,"
         " charged_tokens, llm_started_at, finished_at FROM chat_request_attempts"),
    ],
    ids=["only_a_rewrite", "generation_and_rewrite"],
)
def test_a_stored_rewrite_attempt_is_unreconciled_and_stops_the_run(tmp_path, world, statement):
    driver, _ = make_driver(tmp_path, world, [completed("a [1]", USAGE)])
    driver.run([question()])
    driver.close()
    execute(statement)
    again, inner = make_driver(tmp_path, world, [])
    result = again.run([question("q1"), question("q2")])
    assert result.questions == () and result.unreconciled == {"q1": "non_generation_attempt"}
    assert result.stop_reason == "unreconciled" and result.not_run == ("q2",) and inner.calls == []


class _StubSession:
    """The two reads ``_build_record`` makes for a failed request, without a database."""

    def __init__(self, results):
        self._results = results

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return False

    def begin(self):
        return contextlib.nullcontext()

    def get_bind(self):
        return create_engine("postgresql://u:p@localhost:1/stub_test")  # lazy: nothing connects

    def execute(self, statement):
        return self._results.pop(0)


@pytest.mark.parametrize(
    ("purposes", "code"),
    [
        (("rewrite",), "non_generation_attempt"),
        (("rewrite", "generation"), "non_generation_attempt"),
        (("generation", "rewrite"), "non_generation_attempt"),
        (("unknown",), "non_generation_attempt"),
        ((None,), "non_generation_attempt"),
        # generation rows get past the guard: the next check (an unfinished row) is the one that refuses
        (("generation",), "attempt_still_running"),
    ],
    ids=["rewrite", "rewrite_first", "rewrite_last", "unknown", "null", "generation_passes_the_guard"],
)
def test_only_generation_attempts_reach_invocation_matching(tmp_path, monkeypatch, purposes, code):
    request = SimpleNamespace(id=7, idempotency_key="k", status="failed", error_code="internal_error",
                              assistant_message_id=None)
    attempts = [SimpleNamespace(purpose=p, finished_at=None) for p in purposes]
    results = [SimpleNamespace(scalar_one_or_none=lambda: request),
               SimpleNamespace(scalars=lambda: SimpleNamespace(all=lambda: attempts))]
    driver = RunDriver(session_factory=lambda: _StubSession(results), owner_id=1, inner_provider=ScriptedProvider([]),
                       embedder=FakeEmbedder(), settings=SETTINGS, evidence_dir=tmp_path / "e", run_id="r1",
                       corpus_keys={}, annotate=annotate)
    state = SimpleNamespace(finished=True, dangling=False, request_id=7, idempotency_key="k",
                            outcome={"pipeline_outcome": "failed", "error_code": "internal_error", "request_id": 7})
    monkeypatch.setattr(driver.journal.state, "question", lambda question_id: state, raising=False)
    monkeypatch.setattr(driver, "_assemble", lambda *a: pytest.fail("matching must not be reached"))
    with pytest.raises(ReconciliationError) as caught:
        driver._build_record(question())
    driver.close()
    assert caught.value.code == code and results == []


# ---------------------------------------------------------------- cap, refusals and early stop


def test_cap_stops_the_run_before_a_question_that_could_exceed_it(tmp_path, world):
    driver, inner = make_driver(tmp_path, world, [rate_limited(10), completed("a [1]", USAGE)], call_cap=3)
    result = driver.run([question("q1"), question("q2")])
    assert [q.question_id for q in result.questions] == ["q1"] and result.not_run == ("q2",)
    assert result.stop_reason == "capacity" and result.calls_started == 2 and len(inner.calls) == 2


def test_a_cap_reached_mid_question_refuses_the_retry_and_is_an_anomaly(tmp_path, world):
    holder = {}

    def exhaust(n):
        if n == 1:  # the cap is lowered as the first call runs, so the retry invocation is refused
            holder["driver"].provider._cap = 1

    driver, inner = make_driver(tmp_path, world, [rate_limited(10)], on_call=exhaust)
    holder["driver"] = driver
    result = driver.run([question("q1"), question("q2")])
    (record,) = result.questions
    assert len(inner.calls) == 1 and result.refused_invocations == 1
    assert record.harness_refusal and record.outcome_category is OutcomeCategory.O5_ANOMALY
    (refusal,) = record.refused_invocations
    assert (refusal.invocation_index, refusal.attempt_number, refusal.reason.value) == (2, 2, "run_cap")
    assert record.attempts[1].status is AttemptStatus.REJECTED and record.attempts[1].error_code == "provider_rejected"
    assert record.ledger_status is LedgerStatus.MATCH and record.db_started_attempts == 2
    assert result.stop_reason == "harness_anomaly" and result.not_run == ("q2",)


def test_operator_stop_is_honoured_between_questions(tmp_path, world):
    driver, inner = make_driver(tmp_path, world, [completed("a [1]", USAGE), completed("b [1]", USAGE)])
    calls = iter([False, True])
    result = driver.run([question("q1"), question("q2")], should_stop=lambda: next(calls))
    assert [q.question_id for q in result.questions] == ["q1"] and result.stop_reason == "operator_stop"
    assert result.not_run == ("q2",) and len(inner.calls) == 1


# ---------------------------------------------------------------- interruption


def test_interrupted_is_derived_from_actual_execution_evidence(tmp_path, world):
    """A crash after the attempt was marked started and before the wrapper ran leaves a started attempt with no
    invocation. On resume the pipeline finalizes it (it never starts a second paid generation)."""
    driver, _ = make_driver(tmp_path, world, [])

    def die(*_a):
        raise KeyboardInterrupt  # the process dies before the wrapper journals anything

    driver.provider.generate = die  # type: ignore[method-assign]
    with pytest.raises(KeyboardInterrupt):
        driver.run([question()])
    driver.close()
    attempt = rows("SELECT id, status, llm_started_at FROM chat_request_attempts")[0]
    assert attempt.status == "running" and attempt.llm_started_at is not None
    expire_lease(attempt.id)
    again, inner2 = make_driver(tmp_path, world, [])
    (record,) = again.run([question()]).questions
    assert inner2.calls == [] and record.provider_calls == ()
    assert record.interrupted is True and record.ledger_status is LedgerStatus.INTERRUPTED_ALLOWED
    assert (record.db_started_attempts, record.started_without_invocation) == (1, 1)
    assert record.outcome_category is OutcomeCategory.O4_UNCERTAIN
    assert record.final_attempt_status is AttemptStatus.UNCERTAIN and record.error_code == "lease_expired"
    assert record.capture.status is CaptureStatus.NO_CONTEXT_SUPPLIED


def test_a_clean_run_is_never_marked_interrupted(tmp_path, world):
    driver, _ = make_driver(tmp_path, world, [rate_limited(10), completed("a [1]", USAGE)])
    (record,) = driver.run([question()]).questions
    assert record.interrupted is False and record.started_without_invocation == 0


# ---------------------------------------------------------------- guards


def test_the_application_database_is_refused(tmp_path):
    engine = create_engine("postgresql://u:p@localhost:5/documind_db")  # lazy: nothing connects

    def factory():
        return Session(bind=engine)

    with pytest.raises(DriverError):
        RunDriver(session_factory=factory, owner_id=1, inner_provider=ScriptedProvider([]),
                  embedder=FakeEmbedder(), settings=SETTINGS, evidence_dir=tmp_path / "e", run_id="r1",
                  corpus_keys={}, annotate=annotate)


def test_duplicate_question_ids_are_refused(tmp_path, world):
    driver, _ = make_driver(tmp_path, world, [])
    with pytest.raises(DriverError):
        driver.run([question("q1"), question("q1")])


def test_evidence_must_be_outside_git(tmp_path, world):
    (tmp_path / "repo" / ".git").mkdir(parents=True)
    with pytest.raises(Exception, match="outside any Git"):
        make_driver(tmp_path / "repo", world, [])
    assert EvidenceFiles(tmp_path / "ok").directory.exists()


# ---------------------------------------------------------------- review corrections (journal / evidence integrity)


def _lines(path):
    return path.read_bytes().split(b"\n")[:-1]


def test_every_invocation_of_a_retry_needs_its_own_matching_prompt(tmp_path, world):
    driver, _ = make_driver(tmp_path, world, [rate_limited(10), completed("a [1]", USAGE)])
    driver.run([question()])
    driver.close()
    prompts = tmp_path / "evidence" / "prompts.jsonl"
    first, second = _lines(prompts)
    # the second invocation's prompt record is missing
    prompts.write_bytes(first + b"\n")
    again, _ = make_driver(tmp_path, world, [])
    (record,) = again.run([question()]).questions
    assert record.capture.status is CaptureStatus.UNVERIFIED_LOST and len(record.provider_calls) == 2
    again.close()
    # present but its text no longer matches the hash the journal recorded
    prompts.write_bytes(first + b"\n" + second.replace(b"Question", b"Quest1on") + b"\n")
    third, _ = make_driver(tmp_path, world, [])
    (record,) = third.run([question()]).questions
    assert record.capture.status is CaptureStatus.UNVERIFIED_LOST
    third.close()
    prompts.write_bytes(first + b"\n" + second + b"\n")  # intact: verified again
    fourth, _ = make_driver(tmp_path, world, [])
    (record,) = fourth.run([question()]).questions
    assert record.capture.status is CaptureStatus.VERIFIED


def test_a_corrupt_evidence_file_stops_the_resume_instead_of_looking_like_a_missing_record(tmp_path, world):
    driver, _ = make_driver(tmp_path, world, [completed("a [1]", USAGE)])
    driver.run([question()])
    driver.close()
    prompts = tmp_path / "evidence" / "prompts.jsonl"
    prompts.write_bytes(b"{broken\n" + prompts.read_bytes())
    with pytest.raises(EvidenceError):
        make_driver(tmp_path, world, [])[0].run([question()])


def test_a_missing_raw_answer_for_a_completed_call_is_unreconciled(tmp_path, world):
    driver, _ = make_driver(tmp_path, world, [completed("a [1]", USAGE)])
    driver.run([question()])
    driver.close()
    (tmp_path / "evidence" / "raw_answers.jsonl").write_bytes(b"")
    result = make_driver(tmp_path, world, [])[0].run([question()])
    assert result.unreconciled == {"q1": "raw_answer_missing"}


def test_retry_sleep_is_cumulative_across_a_resumed_question(tmp_path, world):
    def dies(_seconds):
        raise KeyboardInterrupt  # the process is interrupted while sleeping before the retry

    driver, _ = make_driver(tmp_path, world, [rate_limited(1000)])
    driver._sleep = dies
    with pytest.raises(KeyboardInterrupt):
        driver.run([question()])
    driver.close()
    again, inner = make_driver(tmp_path, world, [completed("a [1]", USAGE)])  # resumes without sleeping again
    (record,) = again.run([question()]).questions
    assert record.retry_sleep_ms == 1000  # the time already slept is not lost
    assert record.interrupted is True and record.ledger_status is LedgerStatus.MATCH
    assert [c.invocation_index for c in record.provider_calls] == [1, 2] and len(inner.calls) == 1
    assert record.outcome_category is OutcomeCategory.O1_PUBLISHED


def test_an_ordinary_exception_is_not_interruption_evidence(tmp_path, world):
    from app.rag.chat_pipeline import run_chat_pipeline

    def boom(*_a, **_k):
        raise RuntimeError("harness bug")

    driver, _ = make_driver(tmp_path, world, [], pipeline_runner=boom)
    with pytest.raises(RuntimeError):
        driver.run([question()])
    driver.close()
    state = make_driver(tmp_path, world, [])[0].journal.state.questions["q1"]
    assert (state.errors, state.interruptions) == (1, 0)
    again, _ = make_driver(tmp_path, world, [completed("a [1]", USAGE)], pipeline_runner=run_chat_pipeline)
    (record,) = again.run([question()]).questions
    assert record.interrupted is False  # a plain failure and a re-run never excuse a ledger discrepancy


def test_a_started_attempt_without_an_invocation_is_not_excused_without_interruption(tmp_path, world):
    driver, _ = make_driver(tmp_path, world, [])

    def broken(*_a):
        raise RuntimeError("a bug between the pipeline and the wrapper")

    driver.provider.generate = broken  # type: ignore[method-assign]
    result = driver.run([question(), question("q2")])  # the pipeline settles it as uncertain / internal_error
    (record,) = result.questions
    assert record.interrupted is False and record.ledger_status is LedgerStatus.MISMATCH
    assert (record.db_started_attempts, record.provider_calls) == (1, ()) and record.started_without_invocation == 1
    assert result.stop_reason == "harness_anomaly" and result.not_run == ("q2",)


def test_the_persisted_request_must_agree_with_the_journaled_outcome(tmp_path, world):
    driver, _ = make_driver(tmp_path, world, [rejected()])
    driver.run([question()])
    driver.close()
    execute("UPDATE chat_requests SET error_code='internal_error'")
    assert make_driver(tmp_path, world, [])[0].run([question()]).unreconciled == {"q1": "request_state_mismatch"}


def test_a_request_committed_before_question_finished_is_reconciled_as_a_replay(tmp_path, world):
    driver, _ = make_driver(tmp_path, world, [completed("a [1]", USAGE)])
    driver.run([question()])
    driver.close()
    journal = tmp_path / "evidence" / "journal.jsonl"
    kept = [line for line in _lines(journal) if b'"event":"question_finished"' not in line
            and b'"event":"run_stopped"' not in line]
    journal.write_bytes(b"\n".join(kept) + b"\n")  # the process died after the DB commit, before the journal
    again, inner = make_driver(tmp_path, world, [])
    result = again.run([question()])
    (record,) = result.questions
    assert inner.calls == [] and result.calls_started == 1  # no second paid generation
    assert record.pipeline_outcome is PipelineOutcome.REPLAYED_SUCCESS and record.interrupted is True
    assert record.outcome_category is OutcomeCategory.O5_ANOMALY and record.published_answer_sha256 is None


def test_resume_identity_is_checked_against_the_journal(tmp_path, world):
    driver, _ = make_driver(tmp_path, world, [completed("a [1]", USAGE)])
    driver.run([question()])
    driver.close()
    journal = tmp_path / "evidence" / "journal.jsonl"
    lines = _lines(journal)
    kept = [line for line in lines if b'"event":"question_finished"' not in line
            and b'"event":"run_stopped"' not in line]
    tampered = [line.replace(b'"request_id":1,', b'"request_id":999,') if b'"question_started"' in line else line
                for line in kept]
    journal.write_bytes(b"\n".join(tampered) + b"\n")
    with pytest.raises(DriverError):
        make_driver(tmp_path, world, [])[0].run([question()])


def test_a_request_the_journal_never_recorded_is_refused(tmp_path, world):
    first, _ = make_driver(tmp_path / "one", world, [completed("a [1]", USAGE)])
    first.run([question()])  # the database now holds r1/q1
    with pytest.raises(DriverError):
        make_driver(tmp_path / "two", world, [completed("b [1]", USAGE)])[0].run([question()])


def test_a_journal_from_another_run_cannot_be_driven(tmp_path, world):
    driver, _ = make_driver(tmp_path, world, [completed("a [1]", USAGE)])
    driver.run([question()])
    driver.close()
    with pytest.raises(EvidenceError):
        make_driver(tmp_path, world, [], run_id="other")


# ---------------------------------------------------------------- the rebuild must equal every invocation's prompt


def _two_call_run(tmp_path, world):
    driver, _ = make_driver(tmp_path, world, [rate_limited(10), completed("a [1]", USAGE)])
    (record,) = driver.run([question()]).questions
    driver.close()
    return record, make_driver(tmp_path, world, [])[0]


def test_the_rebuild_is_verified_only_when_it_equals_every_invocation(tmp_path, world):
    record, again = _two_call_run(tmp_path, world)
    assert record.capture.status is CaptureStatus.VERIFIED  # both invocations equal the rebuild
    capture, sources = again._capture(question(), again.journal.state.question("q1"), list(record.provider_calls))
    assert capture.status is CaptureStatus.VERIFIED and sources is not None and len(capture.sources) == 3


def test_a_second_invocation_that_differs_from_the_rebuild_is_never_verified(tmp_path, world):
    record, again = _two_call_run(tmp_path, world)
    first, second = record.provider_calls
    other_user = "Sources:\n(a different prompt on the retry)"
    prompts = tmp_path / "evidence" / "prompts.jsonl"
    one, two = prompts.read_bytes().split(b"\n")[:2]
    changed = json.loads(two)
    changed["user_message"] = other_user
    prompts.write_bytes(one + b"\n" + json.dumps(changed, sort_keys=True, separators=(",", ":"),
                                                  ensure_ascii=False).encode() + b"\n")
    # keep the journal hash consistent with the altered record, so only the rebuild comparison can catch it
    altered = dataclasses.replace(second, user_sha256=sha256_text(other_user))
    capture, sources = again._capture(question(), again.journal.state.question("q1"), [first, altered])
    assert capture.status is CaptureStatus.UNVERIFIED_MISMATCH and capture.rebuilt_equals_captured is False
    assert capture.sources == () and sources is None  # the first invocation matching is not enough


def test_a_first_invocation_that_differs_is_equally_unverified(tmp_path, world):
    record, again = _two_call_run(tmp_path, world)
    first, second = record.provider_calls
    prompts = tmp_path / "evidence" / "prompts.jsonl"
    one, two = prompts.read_bytes().split(b"\n")[:2]
    changed = json.loads(one)
    changed["system_message"] = "tampered"
    prompts.write_bytes(json.dumps(changed, sort_keys=True, separators=(",", ":")).encode() + b"\n" + two + b"\n")
    altered = dataclasses.replace(first, system_sha256=sha256_text("tampered"))
    capture, sources = again._capture(question(), again.journal.state.question("q1"), [altered, second])
    assert capture.status is CaptureStatus.UNVERIFIED_MISMATCH and sources is None


def test_a_missing_prompt_record_is_still_the_safe_lost_status(tmp_path, world):
    record, again = _two_call_run(tmp_path, world)
    prompts = tmp_path / "evidence" / "prompts.jsonl"
    prompts.write_bytes(prompts.read_bytes().split(b"\n")[0] + b"\n")  # the retry's record is gone
    capture, sources = again._capture(question(), again.journal.state.question("q1"), list(record.provider_calls))
    assert capture.status is CaptureStatus.UNVERIFIED_LOST and capture.sources == () and sources is None


# ---------------------------------------------------------------- a recorded question must come back unchanged


def _finished_run(tmp_path, world):
    driver, _ = make_driver(tmp_path, world, [completed("a [1]", USAGE)])
    (record,) = driver.run([question()]).questions
    driver.close()
    return record, (tmp_path / "evidence" / "journal.jsonl")


@pytest.mark.parametrize("changed", [
    {"text": "A different question entirely?"},
    {"section": Section.UNANSWERABLE},
    {"language": "hi"},
])
def test_a_finished_question_resumed_with_altered_input_is_rejected(tmp_path, world, changed):
    _, journal = _finished_run(tmp_path, world)
    before = journal.read_bytes()
    altered = EvalQuestion("q1", changed.get("section", Section.ANSWERABLE),
                           changed.get("text", QUESTION), changed.get("language", "en"))
    again, inner = make_driver(tmp_path, world, [])
    with pytest.raises(DriverError, match="differs"):
        again.run([altered])
    assert journal.read_bytes() == before and inner.calls == []  # nothing was written or called


def test_changing_a_question_id_is_rejected_because_the_recorded_question_is_missing(tmp_path, world):
    _, journal = _finished_run(tmp_path, world)
    before = journal.read_bytes()
    with pytest.raises(DriverError, match="not in the input"):
        make_driver(tmp_path, world, [])[0].run([question("q9")])
    assert journal.read_bytes() == before


def test_an_altered_unfinished_question_is_rejected_too(tmp_path, world):
    driver, _ = make_driver(tmp_path, world, [])

    def die(*_a):
        raise KeyboardInterrupt

    driver.provider.generate = die  # type: ignore[method-assign]
    with pytest.raises(KeyboardInterrupt):
        driver.run([question()])
    driver.close()
    with pytest.raises(DriverError, match="differs"):
        make_driver(tmp_path, world, [])[0].run([EvalQuestion("q1", Section.UNANSWERABLE, QUESTION, "en")])


def test_the_same_input_resumes_and_the_input_hash_covers_every_field():
    from app.rag.evaluation.rag_driver import input_identity

    base = question()
    assert input_identity(base) == input_identity(question())
    variants = [EvalQuestion("q2", base.section, base.question, "en"),
                EvalQuestion("q1", base.section, base.question + " ", "en"),
                EvalQuestion("q1", Section.UNANSWERABLE, base.question, "en"),
                EvalQuestion("q1", base.section, base.question, "hi")]
    assert len({input_identity(base), *map(input_identity, variants)}) == 5


def test_running_the_same_driver_twice_writes_a_legal_stop_and_resume_sequence(tmp_path, world):
    driver, _ = make_driver(tmp_path, world, [completed("a [1]", USAGE)])
    first = driver.run([question()])
    second = driver.run([question()])  # rebuilds from the journal; the journal is legal throughout
    assert first.questions == second.questions
    names = [json.loads(line)["event"] for line in (tmp_path / "evidence" / "journal.jsonl").read_text().splitlines()]
    assert names[0] == "run_started" and names.count("run_stopped") == 2 and names.count("run_resumed") == 1
