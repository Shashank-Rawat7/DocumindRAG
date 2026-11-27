"""C11.1: the V1 RAG baseline report contract (no database, no provider, no dataset files).

A  valid construction and canonical round trip
B  identity: dev-only dataset protection, reproducibility, exact types
C  call counters and the provider-call cap
D  attempt records mirror the DB constraints
E  context capture invariants
F  question records: outcome category, ledger, citations, abstention proxy
G  run status is derived, never trusted
H  report-level consistency and tamper refusal
I  metric / descriptive / evidence records, purity

Run focused: pytest tests/test_evaluation_rag_report.py
"""
import ast
import dataclasses
import json
from pathlib import Path

import pytest

from app.rag.evaluation import rag_report as r
from app.rag.evaluation.schema import EvaluationDataError

MODULE_PATH = Path(r.__file__)
TS = "2026-11-24T10:00:00Z"
TS_MID = "2026-11-24T10:30:00Z"
TS2 = "2026-11-24T11:00:00Z"


def h(ch="a"):
    return ch * 64


IDS = tuple(f"q{i:02d}" for i in range(1, 37))
ANSWERABLE_IDS, UNANSWERABLE_IDS = IDS[:26], IDS[26:]


def identity(**over):
    modules = (r.ModuleHash("app.rag.chat_pipeline", h("1")), r.ModuleHash("app.rag.chat_prompt", h("2")))
    base = {
        "run_id": "run-1", "started_at": TS, "finished_at": TS2, "dataset_version": "eval-dataset-v1.0.0",
        "freeze_record_sha256": h("3"), "dev_file_sha256": h("4"), "dataset_json_sha256": h("5"), "manifest_sha256": h("6"),
        "canonical_manifest_hash": h("7"), "dev_label_binding_hash": h("8"), "split": "dev", "test_split_read": False,
        "dataset_files_read": ("dev.jsonl", "dataset.json", "freeze_record.json", "manifest.json"),
        "question_ids": IDS, "answerable_count": 26, "unanswerable_count": 10, "git_commit": "b" * 40,
        "tracked_tree_clean": True, "index_clean": True, "untracked_runtime_files": (), "withheld_files_check": "not_performed",
        "runtime_module_hashes": modules, "code_identity_sha256": r.combine_module_hashes(modules),
        "python_version": "3.10.12", "corpus_fingerprint_before": h("9"), "corpus_fingerprint_after": h("9"),
        "embedder_signature": "intfloat/multilingual-e5-small", "indexed_signature": "e5-small-v1", "backup_id": "bk-1",
        "backup_sha256": h("c"), "scratch_database_name": "documind_c11_scratch", "model": "openai/gpt-oss-20b",
        "top_k": 4, "prompt_token_budget": 6000, "max_completion_tokens": 800, "provider_timeout_seconds": 30,
        "lease_seconds": 120, "daily_token_limit": 200000, "system_prompt_sha256": h("d"), "bootstrap_seed": 20260101,
        "bootstrap_resamples": 10000, "confidence_level": 0.95, "pacing_seconds": 2.0, "circuit_breaker_threshold": 3,
        "idempotency_key_scheme": "c11-v1:{run_id}:{question_id}", "classifier_version": "test-classifier-0",
        "pattern_table_sha256": h("e"), "normalization_version": "test-norm-0",
    }
    base.update(over)
    return r.RagRunIdentity(**base)


def source(marker=1):
    return r.ContextSource(marker=marker, chunk_id=100 + marker, document_id=7, corpus_key="c1:doc", chunk_index=marker,
                           start_offset=0, end_offset=50, page_start=None, page_end=None, source_version=1,
                           source_sha256=h("5"), chunk_text_sha256=h("f"), span_sha256=h("0"))


def capture(n=2, **over):
    base = {"status": r.CaptureStatus.VERIFIED, "rebuilt_equals_captured": True, "identity_ambiguous": False,
                "sources": tuple(source(i) for i in range(1, n + 1)), "dropped_chunk_ids": (), "estimated_prompt_tokens": 900}
    base.update(over)
    return r.CaptureRecord(**base)


def no_context():
    return r.CaptureRecord(r.CaptureStatus.NO_CONTEXT_SUPPLIED, None, False, (), (), None)


def attempt(**over):
    base = {"attempt_number": 1, "status": r.AttemptStatus.SUCCEEDED, "reserved_tokens": 1000, "prompt_tokens": 700,
                "completion_tokens": 100, "charged_tokens": 800, "error_code": None, "llm_started_at": TS, "finished_at": TS2}
    base.update(over)
    return r.AttemptRecord(**base)


def call(**over):
    base = {"call_index": 1, "invocation_index": 1, "attempt_number": 1, "result_kind": r.ResultKind.COMPLETED, "error_code": None, "prompt_tokens": 700,
                "completion_tokens": 100, "generate_ms": 900, "system_sha256": h("1"), "user_sha256": h("2"),
                "retry_after_ms": None, "raised_class": None}
    base.update(over)
    return r.ProviderCallRecord(**base)


def citation(**over):
    base = {"ordinal": 1, "marker": 1, "chunk_id": 101, "document_id": 7, "chunk_index": 1, "start_offset": 0,
            "end_offset": 50, "page_start": None, "page_end": None, "span_sha256": h("0"), "source_version": 1,
            "source_sha256": h("5")}
    base.update(over)
    return r.CitationRecord(**base)


def answered(qid, section=r.Section.ANSWERABLE, **over):
    base = {
        "question_id": qid, "section": section, "query_language": "en", "retrieval_type": "A", "chat_request_id": f"req-{qid}",
        "idempotency_key": f"key-{qid}", "pipeline_outcome": r.PipelineOutcome.ANSWERED,
        "outcome_category": r.OutcomeCategory.O1_PUBLISHED, "error_code": None, "failure_kind": None,
        "final_attempt_status": r.AttemptStatus.SUCCEEDED, "attempts": (attempt(),), "provider_calls": (call(),),
        "refused_invocations": (), "capture": capture(), "pipeline_wall_ms": 1200, "retry_sleep_ms": 0,
        "raw_answer_sha256": h("a"), "raw_answer_chars": 120, "published_answer_sha256": h("b"), "published_answer_chars": 118,
        "invalid_marker_count": 0, "citations": (citation(),), "abstention_class": r.AbstentionClass.NONE,
        "weak_match_only": False, "abstention_pattern_ids": (), "answer_script_profile": r.ScriptProfile.LATIN,
        "ledger_status": r.LedgerStatus.MATCH, "harness_refusal": False, "db_started_attempts": 1,
        "started_without_invocation": 0, "interrupted": False,
    }
    base.update(over)
    return r.QuestionRecord(**base)


def failed(qid, section=r.Section.UNANSWERABLE, **over):
    base = {
        "pipeline_outcome": r.PipelineOutcome.FAILED, "outcome_category": r.OutcomeCategory.O2_FAILED_NOT_GENERATED,
        "error_code": "internal_error", "failure_kind": "unexpected", "final_attempt_status": r.AttemptStatus.FAILED_BEFORE_CALL,
        "attempts": (attempt(status=r.AttemptStatus.FAILED_BEFORE_CALL, prompt_tokens=None, completion_tokens=None,
                          charged_tokens=0, error_code="internal_error", llm_started_at=None),),
        "provider_calls": (), "capture": no_context(), "raw_answer_sha256": None, "raw_answer_chars": None,
        "published_answer_sha256": None, "published_answer_chars": None, "citations": (), "abstention_class": None,
        "answer_script_profile": r.ScriptProfile.NONE, "db_started_attempts": 0,
    }
    base.update(over)
    return answered(qid, section, **base)


def refused_question(qid, section=r.Section.UNANSWERABLE):
    return failed(
        qid, section, outcome_category=r.OutcomeCategory.O5_ANOMALY, error_code="provider_rejected",
        final_attempt_status=r.AttemptStatus.REJECTED, failure_kind=None,
        attempts=(attempt(status=r.AttemptStatus.REJECTED, prompt_tokens=None, completion_tokens=None,
                          charged_tokens=0, error_code="provider_rejected"),),
        refused_invocations=(r.RefusedInvocation(1, 1, r.RefusalReason.RUN_CAP),), harness_refusal=True,
        db_started_attempts=1)


def all_questions():
    return tuple(answered(q) for q in ANSWERABLE_IDS) + tuple(
        answered(q, r.Section.UNANSWERABLE, citations=(), abstention_class=r.AbstentionClass.NONE)
        for q in UNANSWERABLE_IDS)


def build(questions=None, ident=None, integrity=None, **over):
    ident = ident or identity()
    questions = all_questions() if questions is None else questions
    integrity = integrity or r.RunIntegrity(early_stop=False, duplicate_call_audit_passed=True)
    status, reasons = r.derive_run_status(ident, questions, integrity)
    base = {
        "report_format": r.REPORT_FORMAT, "report_kind": r.REPORT_KIND, "label": r.REPORT_LABEL, "identity": ident,
        "counters": r.derive_counters(questions), "questions": questions, "integrity": integrity, "metrics": (),
        "descriptives": (), "evidence": r.EvidenceRef(h("a"), 1024, len(questions)), "run_status": status, "reasons": reasons,
        "is_v1_baseline": status is r.RunStatus.COMPLETE,
    }
    base.update(over)
    return r.RagBaselineReport(**base)


def refuses(factory, code=None):
    with pytest.raises(EvaluationDataError) as info:
        factory()
    if code is not None:
        assert info.value.issues[0].code == code


# ---------- A ----------

def test_valid_complete_report():
    report = build()
    assert report.run_status is r.RunStatus.COMPLETE and report.reasons == () and report.is_v1_baseline
    assert report.counters == r.CallCounters(48, 36, 36, 0)
    assert r.outcome_distribution(report.questions)["o1_published"] == 36


def test_canonical_round_trip_and_hash():
    report = build()
    data = r.serialize_report(report)
    assert data.endswith(b"\n")
    assert r.serialize_report(build()) == data and r.report_sha256(report) == r.report_sha256(build())
    loaded = r.load_report(data, expected_sha256=r.report_sha256(report))
    assert loaded == report and r.serialize_report(loaded) == data


def test_load_refuses_tampering():
    data = r.serialize_report(build())
    refuses(lambda: r.load_report(data, expected_sha256=h("0")), "REPORT_HASH_MISMATCH")
    refuses(lambda: r.load_report(data.replace(b'"run_status":"complete"', b'"run_status":"incomplete"')),
            "RUN_STATUS_MISMATCH")
    refuses(lambda: r.load_report(data.replace(b'"is_v1_baseline":true', b'"is_v1_baseline":false')),
            "BASELINE_FLAG")
    doc = json.loads(data)
    doc["extra"] = 1
    refuses(lambda: r.load_report(json.dumps(doc).encode()), "LOAD_FIELDS")
    doc = json.loads(data)
    doc["identity"]["test_split_read"] = True
    refuses(lambda: r.load_report(json.dumps(doc).encode()), "TEST_SPLIT_READ")
    refuses(lambda: r.load_report(json.dumps(json.loads(data), indent=2).encode()), "REPORT_NOT_CANONICAL")
    refuses(lambda: r.load_report(b"not json"), "REPORT_UNPARSEABLE")
    refuses(lambda: r.load_report("text"), "LOAD_TYPE")


def test_no_pass_fail_fields():
    names = set()
    for cls in (r.RagBaselineReport, r.RagRunIdentity, r.MetricEntry, r.QuestionRecord, r.RunIntegrity):
        names |= {f.name for f in dataclasses.fields(cls)}
    names -= {"duplicate_call_audit_passed", "circuit_breaker_threshold"}  # audit / harness settings, not verdicts
    assert not [n for n in names if any(w in n for w in ("pass", "threshold", "verdict"))]


# ---------- B ----------

@pytest.mark.parametrize("over,code", [
    ({"split": "test"}, "SPLIT_NOT_DEV"),
    ({"test_split_read": True}, "TEST_SPLIT_READ"),
    ({"dataset_files_read": ("dev.jsonl", "test.jsonl")}, "DATASET_FILE_NOT_ALLOWED"),
    ({"dataset_files_read": ("dev.jsonl", "dev.jsonl")}, "DATASET_FILE_NOT_ALLOWED"),
    ({"manifest_sha256": "A" * 64}, "HASH_INVALID"),
    ({"manifest_sha256": "a" * 63}, "HASH_INVALID"),
    ({"started_at": "2026-11-24 10:00:00"}, "TIMESTAMP_INVALID"),
    ({"started_at": "2026-13-24T10:00:00Z"}, "TIMESTAMP_INVALID"),
    ({"finished_at": "2026-11-24T09:00:00Z"}, "TIMESTAMP_ORDER"),
    ({"scratch_database_name": "documind_db"}, "SCRATCH_DB_INVALID"),
    ({"git_commit": "abc"}, "GIT_COMMIT_INVALID"),
    ({"code_identity_sha256": h("0")}, "CODE_IDENTITY_MISMATCH"),
    ({"top_k": 5}, "TOP_K_INVALID"),
    ({"bootstrap_resamples": 100}, "STATISTICS_SETTING_INVALID"),
    ({"answerable_count": 27}, "SECTION_COUNTS"),
    ({"question_ids": IDS[:35]}, "QUESTION_IDS_INVALID"),
    ({"question_ids": IDS[:35] + ("q01",)}, "QUESTION_IDS_INVALID"),
    ({"prompt_token_budget": True}, "FIELD_TYPE"),
    ({"pacing_seconds": 2}, "FIELD_TYPE"),
    ({"pacing_seconds": float("nan")}, "FIELD_TYPE"),
    ({"untracked_runtime_files": ["x.py"]}, "FIELD_TYPE"),
    ({"pattern_table_sha256": "xyz"}, "HASH_INVALID"),
    ({"withheld_files_check": "verified"}, "WITHHELD_CHECK_INVALID"),  # a pass is never claimed for the withheld files
    ({"withheld_files_check": ()}, "FIELD_TYPE"),
])
def test_identity_refusals(over, code):
    refuses(lambda: identity(**over), code)


def test_classifier_metadata_is_optional_but_recorded():
    ident = identity(classifier_version=None, pattern_table_sha256=None, normalization_version=None)
    assert not ident.classifier_metadata_complete


# ---------- C ----------

@pytest.mark.parametrize("args,code", [
    ((48, 5, 3, 1), "COUNTER_SUM"),
    ((48, 49, 49, 0), "CALL_CAP_EXCEEDED"),
    ((40, 1, 1, 0), "CALL_CAP"),
    ((48, -1, -1, 0), "COUNTER_NUMBERS"),
    ((48, True, 1, 0), "FIELD_TYPE"),
])
def test_counter_refusals(args, code):
    refuses(lambda: r.CallCounters(*args), code)


def test_refusal_does_not_consume_capacity_and_counts_balance():
    assert r.CallCounters(48, 50, 48, 2).provider_calls_started == 48
    qs = all_questions()[:-1] + (refused_question(IDS[-1]),)
    report = build(qs)
    assert report.counters.refused_invocations == 1 and report.counters.provider_calls_started == 35
    assert report.counters.wrapper_invocations == 36


def test_report_counters_must_match_questions():
    refuses(lambda: build(counters=r.CallCounters(48, 35, 35, 0)), "COUNTERS_MISMATCH")


def test_per_question_call_limit():
    refuses(lambda: answered("q01", provider_calls=(call(), call(call_index=2), call(call_index=3))), "CALL_NUMBERS")
    refuses(lambda: answered("q01", provider_calls=(call(call_index=2),)), "CALL_SEQUENCE")


# ---------- D ----------

NO_USAGE = {"prompt_tokens": None, "completion_tokens": None}


@pytest.mark.parametrize("over", [
    {"charged_tokens": 799},
    {"prompt_tokens": 700, "completion_tokens": None},
    {"error_code": "internal_error"},
    {"reserved_tokens": 0},
    {"llm_started_at": None},
    {"finished_at": "bad"},
    {"status": r.AttemptStatus.FAILED_WITH_USAGE},  # needs an error code
    {"status": r.AttemptStatus.FAILED_WITH_USAGE, "error_code": "invalid_response", "charged_tokens": 5},
    dict(status=r.AttemptStatus.FAILED_BEFORE_CALL, error_code="internal_error", charged_tokens=0, **NO_USAGE),
    dict(status=r.AttemptStatus.REJECTED, error_code="provider_rejected", charged_tokens=10, **NO_USAGE),
    dict(status=r.AttemptStatus.UNCERTAIN, error_code="provider_timeout", charged_tokens=0, **NO_USAGE),
    {"status": r.AttemptStatus.RATE_LIMITED, "error_code": "provider_rate_limited", "charged_tokens": 0},
    dict(error_code="made_up", status=r.AttemptStatus.UNCERTAIN, charged_tokens=1000, **NO_USAGE),
    {"attempt_number": 0},
    {"charged_tokens": 800.0},
])
def test_attempt_refusals(over):
    refuses(lambda: attempt(**over))


def test_attempt_valid_variants():
    attempt(prompt_tokens=None, completion_tokens=None, charged_tokens=1000)  # succeeded without usage: reserved
    attempt(status=r.AttemptStatus.FAILED_WITH_USAGE, error_code="invalid_response")
    attempt(status=r.AttemptStatus.UNCERTAIN, error_code="provider_timeout", charged_tokens=1000, **NO_USAGE)
    attempt(status=r.AttemptStatus.RATE_LIMITED, error_code="provider_rate_limited", charged_tokens=0, **NO_USAGE)
    attempt(status=r.AttemptStatus.ABANDONED, error_code="lease_expired", charged_tokens=0, llm_started_at=None,
            **NO_USAGE)


RK = r.ResultKind
A, U = r.Section.ANSWERABLE, r.Section.UNANSWERABLE


@pytest.mark.parametrize("over", [
    {"raised_class": "X"},                                              # raised_class only for RAISED
    {"result_kind": RK.RAISED},                                         # RAISED needs a class (and no usage)
    {"result_kind": RK.RAISED, "raised_class": "X"},                    # ... and carries no usage
    {"result_kind": RK.RAISED, "raised_class": "X", "error_code": "internal_error", **NO_USAGE},
    {"retry_after_ms": 10},                                             # retry-after only for RATE_LIMITED
    {"prompt_tokens": None},                                            # usage is a pair
    {"user_sha256": "zz"},
    {"generate_ms": -1},
    {"error_code": "internal_error"},                                   # COMPLETED carries no error
    {"result_kind": RK.UNUSABLE, "error_code": "provider_timeout"},     # wrong code for the kind
    {"result_kind": RK.UNUSABLE},
    {"result_kind": RK.RATE_LIMITED, "error_code": "provider_rate_limited"},          # no usage allowed
    {"result_kind": RK.RATE_LIMITED, "error_code": "provider_rejected", **NO_USAGE},
    {"result_kind": RK.RATE_LIMITED, "error_code": "provider_rate_limited", "retry_after_ms": 15001, **NO_USAGE},
    {"result_kind": RK.REJECTED, "error_code": "provider_timeout", **NO_USAGE},
    {"result_kind": RK.REJECTED, "error_code": "provider_rejected"},                  # no usage allowed
    {"result_kind": RK.UNCERTAIN, "error_code": "provider_rejected", **NO_USAGE},
    {"result_kind": RK.UNCERTAIN, "error_code": None, **NO_USAGE},
    {"result_kind": RK.UNCERTAIN, "error_code": "provider_timeout", "retry_after_ms": 5, **NO_USAGE},
    {"invocation_index": 0},
    {"attempt_number": 0},
    {"call_index": 3},
])
def test_provider_call_refusals(over):
    refuses(lambda: call(**over))


def test_provider_call_valid_variants():
    call()
    call(prompt_tokens=None, completion_tokens=None)  # a completed result may lack usage
    call(result_kind=RK.UNUSABLE, error_code="invalid_response")
    call(result_kind=RK.UNUSABLE, error_code="invalid_response", **NO_USAGE)
    call(result_kind=RK.RATE_LIMITED, error_code="provider_rate_limited", retry_after_ms=1000, **NO_USAGE)
    call(result_kind=RK.RATE_LIMITED, error_code="provider_rate_limited", retry_after_ms=15000, **NO_USAGE)
    call(result_kind=RK.RATE_LIMITED, error_code="provider_rate_limited", **NO_USAGE)
    for code in ("provider_rejected", "provider_unavailable"):
        call(result_kind=RK.REJECTED, error_code=code, **NO_USAGE)
    for code in ("provider_timeout", "provider_unavailable"):
        call(result_kind=RK.UNCERTAIN, error_code=code, **NO_USAGE)
    call(result_kind=RK.RAISED, raised_class="TimeoutError", error_code=None, **NO_USAGE)


# ---------- E ----------

def test_capture_verified_requires_sources_and_equality():
    capture(1)
    capture(4)
    refuses(lambda: capture(0), "CAPTURE_INVARIANT")
    refuses(lambda: capture(5), "CAPTURE_SOURCES")
    refuses(lambda: capture(rebuilt_equals_captured=False), "CAPTURE_INVARIANT")
    refuses(lambda: capture(identity_ambiguous=True), "CAPTURE_INVARIANT")
    refuses(lambda: capture(rebuilt_equals_captured=None), "CAPTURE_INVARIANT")


def test_capture_markers_contiguous_and_chunks_distinct():
    refuses(lambda: capture(sources=(source(2),)), "CAPTURE_MARKERS")
    refuses(lambda: capture(sources=(source(1), source(3))), "CAPTURE_MARKERS")
    refuses(lambda: capture(dropped_chunk_ids=(101,)), "CAPTURE_CHUNKS")
    refuses(lambda: capture(dropped_chunk_ids=(9, 9)), "CAPTURE_CHUNKS")


def test_capture_other_statuses():
    no_context()
    refuses(lambda: r.CaptureRecord(r.CaptureStatus.NO_CONTEXT_SUPPLIED, None, False, (source(),), (), None),
            "CAPTURE_INVARIANT")
    capture(1, status=r.CaptureStatus.UNVERIFIED_MISMATCH, rebuilt_equals_captured=False)
    capture(1, status=r.CaptureStatus.UNVERIFIED_AMBIGUOUS, identity_ambiguous=True, rebuilt_equals_captured=None)
    capture(0, status=r.CaptureStatus.UNVERIFIED_LOST, rebuilt_equals_captured=None, estimated_prompt_tokens=None)
    refuses(lambda: capture(1, status=r.CaptureStatus.UNVERIFIED_LOST, rebuilt_equals_captured=None),
            "CAPTURE_INVARIANT")


def test_capture_status_agrees_with_started_calls():
    refuses(lambda: answered("q01", provider_calls=()), "CAPTURE_VS_CALLS")
    refuses(lambda: failed("q01", capture=capture()), "CAPTURE_VS_CALLS")


# ---------- F ----------

def test_outcome_category_must_match_pipeline_and_attempt():
    refuses(lambda: answered("q01", outcome_category=r.OutcomeCategory.O2_FAILED_NOT_GENERATED), "OUTCOME_CATEGORY")
    refuses(lambda: failed("q01", outcome_category=r.OutcomeCategory.O1_PUBLISHED), "OUTCOME_CATEGORY")
    assert r.derive_outcome_category(r.PipelineOutcome.FAILED, r.AttemptStatus.UNCERTAIN, False) \
        is r.OutcomeCategory.O4_UNCERTAIN
    assert r.derive_outcome_category(r.PipelineOutcome.FAILED, r.AttemptStatus.FAILED_WITH_USAGE, False) \
        is r.OutcomeCategory.O3_FAILED_GENERATED_UNPUBLISHED
    assert r.derive_outcome_category(r.PipelineOutcome.STOPPED, None, False) is r.OutcomeCategory.O5_ANOMALY
    assert r.derive_outcome_category(r.PipelineOutcome.ANSWERED, r.AttemptStatus.SUCCEEDED, True) \
        is r.OutcomeCategory.O5_ANOMALY


def test_uncertain_and_generated_failures_are_valid_records():
    failed("q27", outcome_category=r.OutcomeCategory.O4_UNCERTAIN, final_attempt_status=r.AttemptStatus.UNCERTAIN,
           error_code="provider_timeout", provider_calls=(call(result_kind=r.ResultKind.UNCERTAIN, error_code="provider_timeout", **NO_USAGE),),
           capture=capture(), db_started_attempts=1,
           attempts=(attempt(status=r.AttemptStatus.UNCERTAIN, error_code="provider_timeout", charged_tokens=1000,
                             **NO_USAGE),))


def test_harness_refusal_forces_anomaly():
    q = refused_question("q27")
    assert q.outcome_category is r.OutcomeCategory.O5_ANOMALY and q.harness_refusal
    refuses(lambda: dataclasses.replace(q, harness_refusal=False), "HARNESS_REFUSAL_FLAG")
    refuses(lambda: dataclasses.replace(q, outcome_category=r.OutcomeCategory.O2_FAILED_NOT_GENERATED),
            "OUTCOME_CATEGORY")


def retry_then_refusal(**over):
    limited = attempt(status=r.AttemptStatus.RATE_LIMITED, error_code="provider_rate_limited", charged_tokens=0,
                      finished_at=TS_MID, **NO_USAGE)
    rejected = attempt(attempt_number=2, status=r.AttemptStatus.REJECTED, error_code="provider_rejected",
                       charged_tokens=0, llm_started_at=TS_MID, **NO_USAGE)
    base = {
        "outcome_category": r.OutcomeCategory.O5_ANOMALY, "error_code": "provider_rejected",
        "final_attempt_status": r.AttemptStatus.REJECTED, "attempts": (limited, rejected), "capture": capture(),
        "provider_calls": (call(result_kind=RK.RATE_LIMITED, error_code="provider_rate_limited",
                                retry_after_ms=500, **NO_USAGE),),
        "refused_invocations": (r.RefusedInvocation(2, 2, r.RefusalReason.RUN_CAP),), "harness_refusal": True,
        "db_started_attempts": 2,
    }
    base.update(over)
    return failed("q27", **base)


def test_refusal_after_started_call_is_verified_but_anomalous():
    q = retry_then_refusal()
    assert q.capture.status is r.CaptureStatus.VERIFIED and q.ledger_status is r.LedgerStatus.MATCH
    assert r.ReasonCode.HARNESS_REFUSAL in r.derive_run_status(identity(), (q,), INTEGRITY_OK)[1]


def test_ledger_reconciliation():
    assert r.derive_ledger_status(2, 1, 1, False) == (r.LedgerStatus.MATCH, 0)
    assert r.derive_ledger_status(2, 1, 0, True) == (r.LedgerStatus.INTERRUPTED_ALLOWED, 1)
    assert r.derive_ledger_status(2, 1, 0, False) == (r.LedgerStatus.MISMATCH, 1)
    assert r.derive_ledger_status(0, 1, 0, True) == (r.LedgerStatus.MISMATCH, 0)
    refuses(lambda: answered("q01", ledger_status=r.LedgerStatus.MISMATCH), "LEDGER_STATUS")
    refuses(lambda: answered("q01", db_started_attempts=2), "DB_STARTED_ATTEMPTS")
    refuses(lambda: answered("q01", started_without_invocation=1), "LEDGER_STATUS")


def test_started_without_invocation_only_when_interrupted():
    kwargs = {
        "outcome_category": r.OutcomeCategory.O4_UNCERTAIN, "final_attempt_status": r.AttemptStatus.UNCERTAIN,
        "error_code": "provider_timeout", "db_started_attempts": 1, "started_without_invocation": 1,
        "attempts": (attempt(status=r.AttemptStatus.UNCERTAIN, error_code="provider_timeout", charged_tokens=1000,
                          **NO_USAGE),)}
    q = failed("q27", interrupted=True, ledger_status=r.LedgerStatus.INTERRUPTED_ALLOWED, **kwargs)
    assert q.started_without_invocation == 1
    refuses(lambda: failed("q27", interrupted=False, ledger_status=r.LedgerStatus.INTERRUPTED_ALLOWED, **kwargs),
            "LEDGER_STATUS")
    q2 = failed("q27", interrupted=False, ledger_status=r.LedgerStatus.MISMATCH, **kwargs)
    assert r.derive_run_status(identity(), (q2,), r.RunIntegrity(False, True))[0] is r.RunStatus.INCOMPLETE


def test_citation_structure():
    refuses(lambda: answered("q01", citations=(citation(ordinal=2),)), "CITATION_SEQUENCE")
    refuses(lambda: answered("q01", citations=(citation(), citation(ordinal=2))), "CITATION_SEQUENCE")  # marker reuse
    refuses(lambda: failed("q27", citations=(citation(),)), "CITATIONS_UNPUBLISHED")
    answered("q01", citations=(citation(), citation(ordinal=2, marker=2, chunk_id=102, chunk_index=2)))
    refuses(lambda: citation(start_offset=5, end_offset=5), "CITATION_NUMBERS")


def test_published_answer_presence():
    refuses(lambda: answered("q01", published_answer_sha256=None, published_answer_chars=None), "PUBLISHED_ANSWER")
    refuses(lambda: answered("q01", raw_answer_sha256=None, raw_answer_chars=None), "RAW_ANSWER_MISSING")
    refuses(lambda: failed("q27", published_answer_sha256=h("b"), published_answer_chars=3), "PUBLISHED_ANSWER")
    refuses(lambda: answered("q01", raw_answer_chars=None), "ANSWER_HASH")


def test_abstention_proxy_rules():
    A, M, N = r.AbstentionClass.ABSTAIN, r.AbstentionClass.MIXED, r.AbstentionClass.NONE
    answered("q27", r.Section.UNANSWERABLE, citations=(), abstention_class=A, abstention_pattern_ids=("P1",))
    refuses(lambda: answered("q27", abstention_class=A, abstention_pattern_ids=("P1",)), "ABSTENTION_ABSTAIN")
    refuses(lambda: answered("q27", citations=(), abstention_class=A), "ABSTENTION_ABSTAIN")
    answered("q01", abstention_class=M, abstention_pattern_ids=("P1",))
    refuses(lambda: answered("q01", citations=(), abstention_class=M, abstention_pattern_ids=("P1",)),
            "ABSTENTION_MIXED")
    answered("q01", abstention_class=N, weak_match_only=True, abstention_pattern_ids=("P5",))
    refuses(lambda: answered("q01", abstention_class=M, weak_match_only=True, abstention_pattern_ids=("P5",)),
            "ABSTENTION_WEAK")
    refuses(lambda: answered("q01", abstention_class=N, weak_match_only=True), "ABSTENTION_WEAK")
    refuses(lambda: answered("q01", abstention_class=N, abstention_pattern_ids=("P1",)), "ABSTENTION_NONE")
    refuses(lambda: answered("q01", abstention_class=None), "ABSTENTION_PRESENCE")
    refuses(lambda: failed("q27", abstention_class=N), "ABSTENTION_PRESENCE")
    refuses(lambda: failed("q27", abstention_pattern_ids=("P1",)), "ABSTENTION_ABSENT")


def test_question_identity_and_types():
    refuses(lambda: answered("bad id!"), "QUESTION_IDENTITY")
    refuses(lambda: answered("q01", retrieval_type="B"), "RETRIEVAL_TYPE")
    refuses(lambda: answered("q01", pipeline_wall_ms=True), "FIELD_TYPE")
    refuses(lambda: answered("q01", attempts=[attempt()]), "FIELD_TYPE")
    refuses(lambda: answered("q01", final_attempt_status=r.AttemptStatus.UNCERTAIN), "FINAL_ATTEMPT_STATUS")
    refuses(lambda: answered("q01", error_code="made_up"), "QUESTION_ERROR_CODE")


# ---------- G ----------

INTEGRITY_OK = r.RunIntegrity(early_stop=False, duplicate_call_audit_passed=True)


def status_of(questions=None, ident=None, integrity=INTEGRITY_OK):
    return r.derive_run_status(ident or identity(), all_questions() if questions is None else questions, integrity)


def test_failed_and_uncertain_questions_keep_run_complete():
    qs = all_questions()[:-2] + (
        failed(IDS[-2]),
        failed(IDS[-1], outcome_category=r.OutcomeCategory.O4_UNCERTAIN,
               final_attempt_status=r.AttemptStatus.UNCERTAIN, error_code="provider_timeout",
               provider_calls=(call(result_kind=r.ResultKind.UNCERTAIN, error_code="provider_timeout", **NO_USAGE),), capture=capture(),
               db_started_attempts=1,
               attempts=(attempt(status=r.AttemptStatus.UNCERTAIN, error_code="provider_timeout",
                                 charged_tokens=1000, **NO_USAGE),)),
    )
    assert status_of(qs) == (r.RunStatus.COMPLETE, ())
    assert build(qs).is_v1_baseline


def test_unverified_context_status():
    bad = answered("q01", capture=capture(1, status=r.CaptureStatus.UNVERIFIED_MISMATCH,
                                           rebuilt_equals_captured=False), citations=())
    qs = (bad,) + all_questions()[1:]
    assert status_of(qs) == (r.RunStatus.COMPLETE_WITH_UNVERIFIED_CONTEXT, (r.ReasonCode.UNVERIFIED_CONTEXT,))
    assert not build(qs).is_v1_baseline


def test_missing_questions_is_incomplete():
    status, reasons = status_of(all_questions()[:30])
    assert status is r.RunStatus.INCOMPLETE and r.ReasonCode.MISSING_QUESTIONS in reasons


def test_refusal_reasons():
    qs = all_questions()[:-1] + (refused_question(IDS[-1]),)
    status, reasons = status_of(qs)
    assert status is r.RunStatus.INCOMPLETE
    assert {r.ReasonCode.HARNESS_REFUSAL, r.ReasonCode.REFUSED_INVOCATION, r.ReasonCode.CALL_CAP_REACHED,
            r.ReasonCode.ANOMALY} <= set(reasons)


@pytest.mark.parametrize("ident_over,reason", [
    ({"tracked_tree_clean": False}, r.ReasonCode.UNCOMMITTED_RUNTIME_CODE),
    ({"index_clean": False}, r.ReasonCode.UNCOMMITTED_RUNTIME_CODE),
    ({"untracked_runtime_files": ("app/core/jsonl_recorder.py",)}, r.ReasonCode.UNCOMMITTED_RUNTIME_CODE),
    ({"corpus_fingerprint_after": h("0")}, r.ReasonCode.CORPUS_CHANGED),
    ({"classifier_version": None}, r.ReasonCode.CLASSIFIER_METADATA_MISSING),
])
def test_identity_driven_reasons(ident_over, reason):
    status, reasons = status_of(ident=identity(**ident_over))
    assert status is r.RunStatus.INCOMPLETE and reason in reasons


def test_integrity_driven_reasons():
    assert r.ReasonCode.EARLY_STOP in status_of(integrity=r.RunIntegrity(True, True))[1]
    assert r.ReasonCode.DUPLICATE_CALL in status_of(integrity=r.RunIntegrity(False, False))[1]


def test_citation_violation_is_derived_not_refused():
    q = answered("q01", citations=(citation(chunk_id=999),))
    assert q.citation_violations == 1
    qs = (q,) + all_questions()[1:]
    assert status_of(qs) == (r.RunStatus.INCOMPLETE, (r.ReasonCode.CITATION_VIOLATION,))
    assert answered("q01", citations=(citation(marker=2, chunk_id=102, chunk_index=2),)).citation_violations == 0


def test_ledger_mismatch_is_derived():
    q = failed("q27", db_started_attempts=1, ledger_status=r.LedgerStatus.MISMATCH, started_without_invocation=1,
               attempts=(attempt(status=r.AttemptStatus.UNCERTAIN, error_code="provider_timeout", charged_tokens=1000,
                                 **NO_USAGE),),
               outcome_category=r.OutcomeCategory.O4_UNCERTAIN, final_attempt_status=r.AttemptStatus.UNCERTAIN,
               error_code="provider_timeout")
    reasons = r.derive_run_status(identity(), (q,), INTEGRITY_OK)[1]
    assert r.ReasonCode.LEDGER_MISMATCH in reasons and r.ReasonCode.JOURNAL_DB_MISMATCH in reasons


# ---------- H ----------

def test_caller_supplied_status_is_not_trusted():
    refuses(lambda: build(run_status=r.RunStatus.INCOMPLETE), "RUN_STATUS_MISMATCH")
    refuses(lambda: build(reasons=(r.ReasonCode.ANOMALY,)), "RUN_STATUS_MISMATCH")
    refuses(lambda: build(is_v1_baseline=False), "BASELINE_FLAG")
    incomplete = build(all_questions()[:30])
    assert incomplete.run_status is r.RunStatus.INCOMPLETE and not incomplete.is_v1_baseline
    refuses(lambda: dataclasses.replace(incomplete, is_v1_baseline=True), "BASELINE_FLAG")


def test_report_question_set_rules():
    refuses(lambda: build(all_questions() + (answered("q01"),)), "QUESTION_SET")
    refuses(lambda: build((answered("q99"),)), "QUESTION_SET")
    too_many = tuple(answered(q, r.Section.ANSWERABLE) for q in IDS[:27])
    refuses(lambda: build(too_many), "SECTION_OVERFLOW")


def test_report_header_pinned():
    refuses(lambda: build(report_kind="validity_pilot"), "REPORT_HEADER")
    refuses(lambda: build(label="Validity pilot"), "REPORT_HEADER")
    refuses(lambda: build(report_format="e1.7-report-1"), "REPORT_HEADER")


def test_unanswerable_section_is_separate_in_records():
    report = build()
    assert sum(q.section is r.Section.UNANSWERABLE for q in report.questions) == 10


# ---------- I ----------

def test_metric_entries():
    ok = r.MetricEntry(r.MetricName.CONTEXT_HIT, A, 20, 26, 20 / 26, 0.6, 0.9, r.IntervalMethod.WILSON, None, None, None)
    assert ok.value == pytest.approx(0.769, abs=1e-3)
    r.MetricEntry(r.MetricName.CONTEXT_HIT, A, 0, 0, None, None, None, r.IntervalMethod.NONE, None, None, None)
    r.MetricEntry(r.MetricName.CITATION_PRECISION, A, 0, 0, None, None, None, r.IntervalMethod.NONE, 0, 3, 2)
    for bad in (
        {"value": 1.5}, {"ci_low": 0.95}, {"numerator": 30}, {"ci_high": None}, {"value": None},
        {"interval_method": r.IntervalMethod.NONE}, {"value": float("inf")}, {"denominator": 0},
    ):
        base = {"name": r.MetricName.CONTEXT_HIT, "section": A, "numerator": 20, "denominator": 26, "value": 20 / 26, "ci_low": 0.6,
                    "ci_high": 0.9, "interval_method": r.IntervalMethod.WILSON, "n_contributing": None,
                    "n_published_without_citation": None, "n_not_published": None}
        base.update(bad)
        refuses(lambda base=base: r.MetricEntry(**base))
    refuses(lambda: r.MetricEntry(r.MetricName.CITATION_PRECISION, A, 1, 2, 0.5, None, None, r.IntervalMethod.NONE,
                                  None, None, None), "PRECISION_COUNTS")


def test_descriptive_and_evidence_entries():
    r.DescriptiveEntry(r.DescriptiveName.GENERATE_MS, 3, 2.0, 2.0, 1.0, 3.0)
    r.DescriptiveEntry(r.DescriptiveName.GENERATE_MS, 0, None, None, None, None)
    refuses(lambda: r.DescriptiveEntry(r.DescriptiveName.GENERATE_MS, 0, 1.0, None, None, None))
    refuses(lambda: r.DescriptiveEntry(r.DescriptiveName.GENERATE_MS, 3, 5.0, 2.0, 1.0, 3.0), "DESCRIPTIVE_ORDER")
    refuses(lambda: r.DescriptiveEntry(r.DescriptiveName.GENERATE_MS, 3, -1.0, 2.0, 1.0, 3.0))
    refuses(lambda: r.EvidenceRef("x", 1, 1), "EVIDENCE_REF")
    refuses(lambda: r.EvidenceRef(h("a"), 0, 1), "EVIDENCE_REF")
    report = build(metrics=(r.MetricEntry(r.MetricName.ZERO_CITATION_RATE, A, 0, 36, 0.0, 0.0, 0.1,
                                          r.IntervalMethod.WILSON, None, None, None),),
                   descriptives=(r.DescriptiveEntry(r.DescriptiveName.GENERATE_MS, 1, 5.0, 5.0, 5.0, 5.0),))
    assert r.load_report(r.serialize_report(report)) == report
    refuses(lambda: build(metrics=(report.metrics[0], report.metrics[0])), "METRIC_DUPLICATE")


# ---------- J: C11.1 review corrections ----------

def interrupted_question(qid="q27", **over):
    base = {
        "outcome_category": r.OutcomeCategory.O4_UNCERTAIN, "final_attempt_status": r.AttemptStatus.UNCERTAIN,
        "error_code": "provider_timeout", "db_started_attempts": 1, "started_without_invocation": 1,
        "interrupted": True, "ledger_status": r.LedgerStatus.INTERRUPTED_ALLOWED,
        "attempts": (attempt(status=r.AttemptStatus.UNCERTAIN, error_code="provider_timeout", charged_tokens=1000,
                             **NO_USAGE),),
    }
    base.update(over)
    return failed(qid, **base)


def test_fix1_interrupted_discrepancy_never_claims_complete():
    qs = all_questions()[:-1] + (interrupted_question(IDS[-1]),)
    report = build(qs)
    assert len(report.questions) == 36
    assert report.run_status is r.RunStatus.INCOMPLETE and not report.is_v1_baseline
    assert r.ReasonCode.INTERRUPTED_DISCREPANCY in report.reasons
    kept = report.questions[-1]  # the record and its interruption metadata are preserved
    assert (kept.interrupted, kept.started_without_invocation, kept.ledger_status) == (
        True, 1, r.LedgerStatus.INTERRUPTED_ALLOWED)
    assert r.load_report(r.serialize_report(report)) == report
    refuses(lambda: build(qs, run_status=r.RunStatus.COMPLETE, reasons=(), is_v1_baseline=True),
            "RUN_STATUS_MISMATCH")


def test_fix1_interrupted_flag_without_discrepancy_does_not_block():
    q = answered("q01", interrupted=True)
    assert status_of((q,) + all_questions()[1:]) == (r.RunStatus.COMPLETE, ())


def question_for(c, a):
    """A FAILED-pipeline question around one (call, attempt) pair, for compatibility checks."""
    return failed("q27", attempts=(a,), provider_calls=(c,), capture=capture(), db_started_attempts=1,
                  outcome_category=r.derive_outcome_category(r.PipelineOutcome.FAILED, a.status, False),
                  final_attempt_status=a.status, error_code=a.error_code)


def test_fix2_attempt_call_status_compatibility():
    ok = {"attempts": (attempt(),), "provider_calls": (call(),)}
    answered("q01", **ok)
    unusable_usage = call(result_kind=RK.UNUSABLE, error_code="invalid_response")
    failed_usage = attempt(status=r.AttemptStatus.FAILED_WITH_USAGE, error_code="invalid_response")
    uncertain = attempt(status=r.AttemptStatus.UNCERTAIN, error_code="invalid_response", charged_tokens=1000,
                        **NO_USAGE)
    bad = [
        (call(result_kind=RK.REJECTED, error_code="provider_rejected", **NO_USAGE), attempt()),    # kind vs succeeded
        (call(), attempt(status=r.AttemptStatus.REJECTED, error_code="provider_rejected", charged_tokens=0,
                         **NO_USAGE)),                                                              # completed vs rejected
        (call(prompt_tokens=1, completion_tokens=1), attempt()),                                    # usage differs
        (unusable_usage, uncertain),                                                                # usage -> failed_with_usage
        (call(result_kind=RK.UNUSABLE, error_code="invalid_response", **NO_USAGE), failed_usage),   # no usage -> uncertain
        (unusable_usage, attempt(status=r.AttemptStatus.FAILED_WITH_USAGE, error_code="internal_error")),
        (call(result_kind=RK.RATE_LIMITED, error_code="provider_rate_limited", retry_after_ms=1, **NO_USAGE),
         attempt()),
        (call(result_kind=RK.UNCERTAIN, error_code="provider_timeout", **NO_USAGE),
         attempt(status=r.AttemptStatus.UNCERTAIN, error_code="provider_unavailable", charged_tokens=1000,
                 **NO_USAGE)),                                                                      # code differs
        (call(result_kind=RK.REJECTED, error_code="provider_unavailable", **NO_USAGE),
         attempt(status=r.AttemptStatus.REJECTED, error_code="provider_rejected", charged_tokens=0, **NO_USAGE)),
        (call(result_kind=RK.RAISED, raised_class="X", **NO_USAGE),
         attempt(status=r.AttemptStatus.UNCERTAIN, error_code="provider_timeout", charged_tokens=1000, **NO_USAGE)),
    ]
    for c, a in bad:
        refuses(lambda c=c, a=a: question_for(c, a), "CALL_ATTEMPT_MISMATCH")


def test_fix2_valid_compatible_pairs():
    pairs = [
        (call(result_kind=RK.RAISED, raised_class="X", **NO_USAGE),
         attempt(status=r.AttemptStatus.UNCERTAIN, error_code="internal_error", charged_tokens=1000, **NO_USAGE)),
        (call(result_kind=RK.UNCERTAIN, error_code="provider_timeout", **NO_USAGE),
         attempt(status=r.AttemptStatus.UNCERTAIN, error_code="provider_timeout", charged_tokens=1000, **NO_USAGE)),
        (call(result_kind=RK.REJECTED, error_code="provider_unavailable", **NO_USAGE),
         attempt(status=r.AttemptStatus.REJECTED, error_code="provider_unavailable", charged_tokens=0, **NO_USAGE)),
        (call(), attempt(status=r.AttemptStatus.FAILED_WITH_USAGE, error_code="invalid_response")),  # publish failed
        (call(prompt_tokens=None, completion_tokens=None),
         attempt(status=r.AttemptStatus.UNCERTAIN, error_code="internal_error", charged_tokens=1000, **NO_USAGE)),
        (call(result_kind=RK.UNUSABLE, error_code="invalid_response", **NO_USAGE),
         attempt(status=r.AttemptStatus.UNCERTAIN, error_code="invalid_response", charged_tokens=1000, **NO_USAGE)),
    ]
    for c, a in pairs:
        question_for(c, a)


def test_fix2_call_must_map_to_a_started_attempt():
    refuses(lambda: answered("q01", provider_calls=(call(attempt_number=2),)), "INVOCATION_ATTEMPT")
    refuses(lambda: failed("q27", provider_calls=(call(),), capture=capture()), "INVOCATION_ATTEMPT")  # attempt unstarted


def test_fix2_one_invocation_per_attempt_in_order():
    second = call(call_index=2, invocation_index=2, attempt_number=1, system_sha256=h("1"), user_sha256=h("2"))
    first = call(result_kind=RK.RATE_LIMITED, error_code="provider_rate_limited", retry_after_ms=10, **NO_USAGE)
    limited = attempt(status=r.AttemptStatus.RATE_LIMITED, error_code="provider_rate_limited", charged_tokens=0,
                      **NO_USAGE)
    refuses(lambda: answered("q01", attempts=(limited,), provider_calls=(first, second),
                             final_attempt_status=r.AttemptStatus.RATE_LIMITED), "INVOCATION_ATTEMPT_ORDER")  # one attempt cannot serve two invocations
    two = (attempt(status=r.AttemptStatus.RATE_LIMITED, error_code="provider_rate_limited", charged_tokens=0,
                   finished_at=TS_MID, **NO_USAGE),
           attempt(attempt_number=2, llm_started_at=TS_MID))
    good = call(call_index=2, invocation_index=2, attempt_number=2)
    answered("q01", attempts=two, provider_calls=(first, good), db_started_attempts=2)
    swapped = call(call_index=2, invocation_index=2, attempt_number=1)
    refuses(lambda: answered("q01", attempts=two, provider_calls=(first, swapped), db_started_attempts=2),
            "INVOCATION_ATTEMPT_ORDER")
    gap = call(call_index=2, invocation_index=3, attempt_number=2)
    refuses(lambda: answered("q01", attempts=two, provider_calls=(first, gap), db_started_attempts=2),
            "INVOCATION_SEQUENCE")
    refuses(lambda: answered("q01", provider_calls=(call(invocation_index=2),)), "INVOCATION_SEQUENCE")


def test_fix2_retry_sequence_requires_a_retryable_rate_limit():
    two = (attempt(status=r.AttemptStatus.RATE_LIMITED, error_code="provider_rate_limited", charged_tokens=0,
                   finished_at=TS_MID, **NO_USAGE),
           attempt(attempt_number=2, llm_started_at=TS_MID))
    second = call(call_index=2, invocation_index=2, attempt_number=2)
    no_retry_after = call(result_kind=RK.RATE_LIMITED, error_code="provider_rate_limited", **NO_USAGE)
    refuses(lambda: answered("q01", attempts=two, provider_calls=(no_retry_after, second), db_started_attempts=2),
            "RETRY_SEQUENCE")
    not_limited = (attempt(status=r.AttemptStatus.UNCERTAIN, error_code="provider_timeout", charged_tokens=1000,
                           finished_at=TS_MID, **NO_USAGE), two[1])
    after_uncertain = call(result_kind=RK.UNCERTAIN, error_code="provider_timeout", **NO_USAGE)
    refuses(lambda: answered("q01", attempts=not_limited, provider_calls=(after_uncertain, second),
                             db_started_attempts=2), "RETRY_SEQUENCE")


def test_fix4_prompt_identity_across_retries():
    two = (attempt(status=r.AttemptStatus.RATE_LIMITED, error_code="provider_rate_limited", charged_tokens=0,
                   finished_at=TS_MID, **NO_USAGE),
           attempt(attempt_number=2, llm_started_at=TS_MID))
    first = call(result_kind=RK.RATE_LIMITED, error_code="provider_rate_limited", retry_after_ms=10, **NO_USAGE)
    same = call(call_index=2, invocation_index=2, attempt_number=2)
    answered("q01", attempts=two, provider_calls=(first, same), db_started_attempts=2)
    for field in ("system_sha256", "user_sha256"):
        changed = call(call_index=2, invocation_index=2, attempt_number=2, **{field: h("9")})
        refuses(lambda changed=changed: answered("q01", attempts=two, provider_calls=(first, changed),
                                                 db_started_attempts=2), "PROMPT_IDENTITY")


def test_fix5_refusal_sequencing_and_association():
    retry_then_refusal()  # valid
    # unassociated: no such attempt / the attempt is not a rejected one
    refuses(lambda: retry_then_refusal(refused_invocations=(r.RefusedInvocation(2, 5, r.RefusalReason.RUN_CAP),)),
            "INVOCATION_ATTEMPT")
    refuses(lambda: retry_then_refusal(refused_invocations=(r.RefusedInvocation(2, 1, r.RefusalReason.RUN_CAP),)),
            "INVOCATION_ATTEMPT_ORDER")
    # duplicate invocation index / out of order / gaps
    dup = (r.RefusedInvocation(1, 2, r.RefusalReason.RUN_CAP),)
    refuses(lambda: retry_then_refusal(refused_invocations=dup), "INVOCATION_SEQUENCE")
    refuses(lambda: retry_then_refusal(refused_invocations=(r.RefusedInvocation(3, 2, r.RefusalReason.RUN_CAP),)),
            "INVOCATION_SEQUENCE")
    twice = (r.RefusedInvocation(1, 1, r.RefusalReason.RUN_CAP), r.RefusedInvocation(1, 1, r.RefusalReason.RUN_CAP))
    refuses(lambda: dataclasses.replace(refused_question("q27"), refused_invocations=twice), "INVOCATION_SEQUENCE")
    # a refusal answers with REJECTED provider_rejected
    wrong = attempt(attempt_number=2, status=r.AttemptStatus.REJECTED, error_code="provider_unavailable",
                    charged_tokens=0, llm_started_at=TS_MID, **NO_USAGE)
    first = retry_then_refusal().attempts[0]
    refuses(lambda: retry_then_refusal(attempts=(first, wrong), error_code="provider_unavailable"),
            "REFUSAL_ATTEMPT_MISMATCH")
    # the question-limit reason needs two started calls before it
    refuses(lambda: retry_then_refusal(
        refused_invocations=(r.RefusedInvocation(2, 2, r.RefusalReason.QUESTION_LIMIT),)), "REFUSAL_REASON")
    # a refusal ends the question: nothing may follow it
    refuses(lambda: dataclasses.replace(
        refused_question("q27"), provider_calls=(call(call_index=1, invocation_index=2, attempt_number=2),),
        capture=capture()), "RETRY_SEQUENCE")


def test_fix5_question_limit_refusal_after_two_calls():
    a1 = attempt(status=r.AttemptStatus.RATE_LIMITED, error_code="provider_rate_limited", charged_tokens=0,
                 finished_at="2026-11-24T10:20:00Z", **NO_USAGE)
    a2 = attempt(attempt_number=2, status=r.AttemptStatus.RATE_LIMITED, error_code="provider_rate_limited",
                 charged_tokens=0, llm_started_at="2026-11-24T10:20:00Z", finished_at=TS_MID, **NO_USAGE)
    a3 = attempt(attempt_number=3, status=r.AttemptStatus.REJECTED, error_code="provider_rejected", charged_tokens=0,
                 llm_started_at=TS_MID, **NO_USAGE)
    limited = {"result_kind": RK.RATE_LIMITED, "error_code": "provider_rate_limited", "retry_after_ms": 10, **NO_USAGE}
    q = failed("q27", outcome_category=r.OutcomeCategory.O5_ANOMALY, error_code="provider_rejected",
               final_attempt_status=r.AttemptStatus.REJECTED, attempts=(a1, a2, a3), capture=capture(),
               provider_calls=(call(**limited), call(call_index=2, invocation_index=2, attempt_number=2, **limited)),
               refused_invocations=(r.RefusedInvocation(3, 3, r.RefusalReason.QUESTION_LIMIT),),
               harness_refusal=True, db_started_attempts=3)
    assert q.ledger_status is r.LedgerStatus.MATCH


def test_fix3_citation_source_identity():
    base = answered("q01")
    assert base.citation_violations == 0
    for field, value in (("source_sha256", h("7")), ("chunk_index", 9), ("source_version", 2),
                         ("page_start", 1), ("document_id", 8), ("start_offset", 1), ("span_sha256", h("7"))):
        extra = {"page_end": 2} if field == "page_start" else {}
        q = answered("q01", citations=(citation(**{field: value}, **extra),))  # marker and chunk id still match
        assert q.citation_violations == 1, field
        qs = (q,) + all_questions()[1:]
        assert status_of(qs) == (r.RunStatus.INCOMPLETE, (r.ReasonCode.CITATION_VIOLATION,)), field
    # the chunk text hash is a different identity and is not what a citation snapshots
    assert answered("q01", capture=capture(2, sources=(
        dataclasses.replace(source(1), chunk_text_sha256=h("8")), source(2)))).citation_violations == 0


def test_fix3_citation_and_source_columns_mirror_the_db():
    for bad in ({"marker": 1000}, {"chunk_index": -1}, {"source_version": 0}, {"page_start": 0, "page_end": 1},
                {"page_start": 2, "page_end": 1}, {"page_start": 1}, {"source_sha256": "A" * 64}):
        refuses(lambda bad=bad: citation(**bad))
    citation(page_start=1, page_end=3)
    refuses(lambda: dataclasses.replace(source(), source_version=0), "SOURCE_NUMBERS")
    refuses(lambda: dataclasses.replace(source(), source_sha256="x"), "HASH_INVALID")


def test_fix7_attempt_timestamps():
    refuses(lambda: attempt(finished_at=None), "FIELD_TYPE")  # terminal attempts always have finished_at
    refuses(lambda: attempt(llm_started_at=TS2, finished_at=TS), "ATTEMPT_TIME_ORDER")
    attempt(llm_started_at=TS, finished_at=TS)  # equal is allowed: one-second resolution
    attempt(status=r.AttemptStatus.FAILED_BEFORE_CALL, error_code="internal_error", charged_tokens=0, llm_started_at=None,
            finished_at=TS, **NO_USAGE)
    refuses(lambda: attempt(finished_at="2026-11-24T10:00:00+00:00"), "TIMESTAMP_INVALID")
    # a later attempt may not begin before the earlier one finished (one running attempt at a time)
    first = attempt(status=r.AttemptStatus.RATE_LIMITED, error_code="provider_rate_limited", charged_tokens=0,
                    finished_at=TS_MID, **NO_USAGE)
    second = attempt(attempt_number=2, llm_started_at=TS, finished_at=TS2)
    refuses(lambda: answered("q01", attempts=(first, second), db_started_attempts=2), "ATTEMPT_TIME_ORDER")


def test_fix7_attempts_must_lie_inside_the_run_window():
    late = attempt(finished_at="2026-11-24T12:00:00Z")
    qs = (answered("q01", attempts=(late,)),) + all_questions()[1:]
    refuses(lambda: build(qs), "ATTEMPT_OUTSIDE_RUN")
    early = attempt(llm_started_at="2026-11-24T09:00:00Z")
    refuses(lambda: build((answered("q01", attempts=(early,)),) + all_questions()[1:]), "ATTEMPT_OUTSIDE_RUN")


def test_fix8_metric_interval_requires_a_value():
    ok = {"name": r.MetricName.CONTEXT_HIT, "section": A, "numerator": 0, "denominator": 0, "value": None, "ci_low": None,
          "ci_high": None, "interval_method": r.IntervalMethod.NONE, "n_contributing": None,
          "n_published_without_citation": None, "n_not_published": None}
    r.MetricEntry(**ok)
    refuses(lambda: r.MetricEntry(**{**ok, "ci_low": 0.0, "ci_high": 1.0, "interval_method": r.IntervalMethod.WILSON}),
            "METRIC_INTERVAL_WITHOUT_VALUE")
    precision = {**ok, "name": r.MetricName.CITATION_PRECISION, "n_contributing": 0, "n_published_without_citation": 2,
                 "n_not_published": 1}
    r.MetricEntry(**precision)  # zero contributing questions: no value, no interval, counts still reported
    refuses(lambda: r.MetricEntry(**{**precision, "ci_low": 0.1, "ci_high": 0.2,
                                     "interval_method": r.IntervalMethod.BOOTSTRAP}),
            "METRIC_INTERVAL_WITHOUT_VALUE")
    refuses(lambda: r.MetricEntry(**{**ok, "denominator": 5, "ci_low": 0.1, "ci_high": 0.2,
                                     "interval_method": r.IntervalMethod.WILSON}), "METRIC_VALUE_PRESENCE")
    r.MetricEntry(**{**ok, "numerator": 3, "denominator": 5, "value": 0.6, "ci_low": 0.2, "ci_high": 0.9,
                     "interval_method": r.IntervalMethod.WILSON})


def test_fix9_evidence_reference_counts_only_what_is_guaranteed():
    r.EvidenceRef(h("a"), 2048, 0)
    r.EvidenceRef(h("a"), 2048, 120)  # more records than questions: events, not one record per question
    r.EvidenceRef(h("a"), 10, 3)
    r.EvidenceRef(h("a"), 5, 5)       # each record needs at least its newline
    refuses(lambda: r.EvidenceRef(h("a"), 5, 6), "EVIDENCE_REF")
    refuses(lambda: r.EvidenceRef(h("a"), 0, 0), "EVIDENCE_REF")
    refuses(lambda: r.EvidenceRef(h("a"), 10, -1), "EVIDENCE_REF")
    assert build(evidence=r.EvidenceRef(h("a"), 4096, 7)).questions  # no tie to the question count


# ---------- K: three remaining C11.1 contract fixes ----------

IM = r.IntervalMethod


def metric(name, method, section=A, **over):
    """A metric with a computed value 0.5; its interval (if any) uses ``method``."""
    has_ci = method is not IM.NONE
    base = {"name": name, "section": section, "numerator": 5, "denominator": 10, "value": 0.5,
            "ci_low": 0.3 if has_ci else None, "ci_high": 0.7 if has_ci else None, "interval_method": method,
            "n_contributing": None, "n_published_without_citation": None, "n_not_published": None}
    if name is r.MetricName.CITATION_PRECISION:
        base.update(n_contributing=10, n_published_without_citation=0, n_not_published=0)
    base.update(over)
    return r.MetricEntry(**base)


def test_fix1_same_metric_in_both_sections_is_accepted():
    zero_a = metric(r.MetricName.ZERO_CITATION_RATE, IM.WILSON, A)
    zero_u = metric(r.MetricName.ZERO_CITATION_RATE, IM.WILSON, U, numerator=2, denominator=10, value=0.2,
                    ci_low=0.1, ci_high=0.4)
    proxy_a = metric(r.MetricName.PHRASE_MATCH_ABSTENTION_PROXY, IM.WILSON, A)
    proxy_u = metric(r.MetricName.PHRASE_MATCH_ABSTENTION_PROXY, IM.WILSON, U, numerator=8, denominator=10,
                     value=0.8, ci_low=0.5, ci_high=0.9)
    report = build(metrics=(zero_a, zero_u, proxy_a, proxy_u))
    assert {(m.name.value, m.section.value) for m in report.metrics} == {
        ("zero_citation_rate", "answerable"), ("zero_citation_rate", "unanswerable"),
        ("phrase_match_abstention_proxy", "answerable"), ("phrase_match_abstention_proxy", "unanswerable")}
    by_key = {(m.name, m.section): m.value for m in report.metrics}  # the sections stay independent, never pooled
    assert by_key[(r.MetricName.ZERO_CITATION_RATE, A)] == 0.5 and by_key[(r.MetricName.ZERO_CITATION_RATE, U)] == 0.2
    assert r.load_report(r.serialize_report(report)) == report


def test_fix1_duplicate_name_and_section_is_rejected():
    m = metric(r.MetricName.ZERO_CITATION_RATE, IM.WILSON, A)
    refuses(lambda: build(metrics=(m, m)), "METRIC_DUPLICATE")
    refuses(lambda: build(metrics=(m, metric(r.MetricName.ZERO_CITATION_RATE, IM.WILSON, A, value=0.4))),
            "METRIC_DUPLICATE")
    build(metrics=(m, metric(r.MetricName.CONTEXT_HIT, IM.WILSON, A)))  # different names in one section: fine


def test_fix1_section_must_be_a_section():
    refuses(lambda: metric(r.MetricName.CONTEXT_HIT, IM.WILSON, section="answerable"), "FIELD_TYPE")
    refuses(lambda: metric(r.MetricName.CONTEXT_HIT, IM.WILSON, section=None), "FIELD_TYPE")


REQUIRED = {
    r.MetricName.CONTEXT_HIT: IM.WILSON,
    r.MetricName.CONTEXT_UNIT_RECALL: IM.BOOTSTRAP,
    r.MetricName.CONTEXT_COVERAGE: IM.BOOTSTRAP,
    r.MetricName.CITATION_VALIDITY: IM.NONE,
    r.MetricName.CITATION_EVIDENCE_ALIGNMENT: IM.WILSON,
    r.MetricName.CITATION_PRECISION: IM.BOOTSTRAP,
    r.MetricName.ZERO_CITATION_RATE: IM.WILSON,
    r.MetricName.PHRASE_MATCH_ABSTENTION_PROXY: IM.WILSON,
}


ANSWERABLE_ONLY = {r.MetricName.CONTEXT_HIT, r.MetricName.CONTEXT_UNIT_RECALL, r.MetricName.CONTEXT_COVERAGE,
                   r.MetricName.CITATION_EVIDENCE_ALIGNMENT, r.MetricName.CITATION_PRECISION}
BOTH_SECTIONS = {r.MetricName.CITATION_VALIDITY, r.MetricName.ZERO_CITATION_RATE,
                 r.MetricName.PHRASE_MATCH_ABSTENTION_PROXY}


def test_fix_section_table_is_complete_and_exact():
    assert ANSWERABLE_ONLY | BOTH_SECTIONS == set(r.MetricName) and not ANSWERABLE_ONLY & BOTH_SECTIONS
    assert {n for n, sec in r.ALLOWED_SECTIONS.items() if sec == {A}} == ANSWERABLE_ONLY
    assert {n for n, sec in r.ALLOWED_SECTIONS.items() if sec == {A, U}} == BOTH_SECTIONS


@pytest.mark.parametrize("name", list(REQUIRED), ids=lambda n: n.value)
def test_fix_metric_section_combinations(name):
    metric(name, REQUIRED[name], A)  # every metric exists for answerable questions
    if name in BOTH_SECTIONS:
        metric(name, REQUIRED[name], U)
    else:
        refuses(lambda: metric(name, REQUIRED[name], U), "METRIC_SECTION")


def test_fix_unsupported_metric_section_cannot_enter_a_report():
    bad = metric(r.MetricName.CONTEXT_HIT, IM.WILSON, A)
    refuses(lambda: dataclasses.replace(bad, section=U), "METRIC_SECTION")
    refuses(lambda: build(metrics=(metric(r.MetricName.CITATION_PRECISION, IM.BOOTSTRAP, U),)), "METRIC_SECTION")
    data = r.serialize_report(build(metrics=(bad,)))
    refuses(lambda: r.load_report(data.replace(b'"section":"answerable","value"', b'"section":"unanswerable","value"')),
            "METRIC_SECTION")
    for name in BOTH_SECTIONS:  # supported in both sections, independently
        build(metrics=(metric(name, REQUIRED[name], A), metric(name, REQUIRED[name], U)))


def test_fix2_required_method_table_is_complete_and_exact():
    assert r.REQUIRED_INTERVAL_METHOD == REQUIRED
    assert set(REQUIRED) == set(r.MetricName)


@pytest.mark.parametrize("name", list(REQUIRED), ids=lambda n: n.value)
def test_fix2_required_method_accepted_and_every_other_method_rejected(name):
    metric(name, REQUIRED[name])
    for other in IM:
        if other is not REQUIRED[name]:
            refuses(lambda other=other: metric(name, other), "METRIC_INTERVAL_METHOD")


def test_fix2_named_incompatibilities():
    refuses(lambda: metric(r.MetricName.CONTEXT_HIT, IM.BOOTSTRAP), "METRIC_INTERVAL_METHOD")
    refuses(lambda: metric(r.MetricName.CONTEXT_UNIT_RECALL, IM.WILSON), "METRIC_INTERVAL_METHOD")
    refuses(lambda: metric(r.MetricName.CITATION_PRECISION, IM.WILSON), "METRIC_INTERVAL_METHOD")
    for method in (IM.WILSON, IM.BOOTSTRAP):  # a metric that takes no interval rejects any interval metadata
        refuses(lambda method=method: metric(r.MetricName.CITATION_VALIDITY, method), "METRIC_INTERVAL_METHOD")
    metric(r.MetricName.CITATION_VALIDITY, IM.NONE)


def test_fix2_a_computed_value_needs_its_required_interval():
    # no interval at all is not accepted for a metric that requires one (no silent coercion either way)
    refuses(lambda: metric(r.MetricName.CONTEXT_HIT, IM.NONE), "METRIC_INTERVAL_METHOD")
    refuses(lambda: metric(r.MetricName.CONTEXT_COVERAGE, IM.NONE), "METRIC_INTERVAL_METHOD")


def test_fix2_existing_value_and_zero_denominator_rules_still_hold():
    for name, required in REQUIRED.items():
        counts = {"n_contributing": 0, "n_published_without_citation": 1, "n_not_published": 0} \
            if name is r.MetricName.CITATION_PRECISION else {}
        empty = {"numerator": 0, "denominator": 0, "value": None, "ci_low": None, "ci_high": None,
                 "interval_method": IM.NONE, **counts}
        metric(name, IM.NONE, **empty)  # no value: no interval, whatever method the metric requires
        if required is not IM.NONE:  # an interval cannot be carried without a value, even the required kind
            refuses(lambda name=name, required=required, empty=empty: metric(
                name, required, **{**empty, "ci_low": 0.1, "ci_high": 0.2, "interval_method": required}),
                "METRIC_INTERVAL_WITHOUT_VALUE")
    refuses(lambda: metric(r.MetricName.CONTEXT_HIT, IM.WILSON, ci_low=0.6), "METRIC_INTERVAL_ORDER")
    refuses(lambda: metric(r.MetricName.CONTEXT_HIT, IM.WILSON, ci_high=1.2), "METRIC_RANGE")
    refuses(lambda: metric(r.MetricName.CONTEXT_HIT, IM.WILSON, ci_high=None), "METRIC_INTERVAL")


def first_rate_limited(retry_after=500, **over):
    """One rate-limited call (with or without a retry-after), settled as a rate-limited attempt."""
    limited = attempt(status=r.AttemptStatus.RATE_LIMITED, error_code="provider_rate_limited", charged_tokens=0,
                      **NO_USAGE)
    c = call(result_kind=RK.RATE_LIMITED, error_code="provider_rate_limited", retry_after_ms=retry_after, **NO_USAGE)
    base = {
        "outcome_category": r.OutcomeCategory.O2_FAILED_NOT_GENERATED, "error_code": "provider_rate_limited",
        "final_attempt_status": r.AttemptStatus.RATE_LIMITED, "attempts": (limited,), "provider_calls": (c,),
        "capture": capture(), "db_started_attempts": 1,
    }
    base.update(over)
    return failed("q27", **base)


def test_fix3_terminal_first_rate_limit_with_retry_after_needs_an_interruption():
    refuses(lambda: first_rate_limited(), "RETRY_NOT_PERFORMED")
    refuses(lambda: first_rate_limited(interrupted=False), "RETRY_NOT_PERFORMED")
    q = first_rate_limited(interrupted=True)  # explained by the existing interrupted flag
    assert q.interrupted and q.ledger_status is r.LedgerStatus.MATCH and q.outcome_category.value == "o2_failed_not_generated"
    assert status_of((q,) + all_questions()[:26])[0] is r.RunStatus.INCOMPLETE  # (missing questions, not this record)
    assert r.derive_run_status(identity(), (q,), INTEGRITY_OK)[1].count(r.ReasonCode.INTERRUPTED_DISCREPANCY) == 0


def test_fix3_a_first_rate_limit_without_retry_after_is_terminal_by_design():
    q = first_rate_limited(retry_after=None)  # the pipeline fails the request: nothing to explain
    assert not q.interrupted


def test_fix3_second_rate_limit_may_end_the_question():
    first = attempt(status=r.AttemptStatus.RATE_LIMITED, error_code="provider_rate_limited", charged_tokens=0,
                    finished_at=TS_MID, **NO_USAGE)
    second = attempt(attempt_number=2, status=r.AttemptStatus.RATE_LIMITED, error_code="provider_rate_limited",
                     charged_tokens=0, llm_started_at=TS_MID, **NO_USAGE)
    one = call(result_kind=RK.RATE_LIMITED, error_code="provider_rate_limited", retry_after_ms=10, **NO_USAGE)
    for retry_after in (None, 10):  # the per-question retry limit ends it either way
        two = call(call_index=2, invocation_index=2, attempt_number=2, result_kind=RK.RATE_LIMITED,
                   error_code="provider_rate_limited", retry_after_ms=retry_after, **NO_USAGE)
        q = failed("q27", outcome_category=r.OutcomeCategory.O2_FAILED_NOT_GENERATED,
                   error_code="provider_rate_limited", final_attempt_status=r.AttemptStatus.RATE_LIMITED,
                   attempts=(first, second), provider_calls=(one, two), capture=capture(), db_started_attempts=2)
        assert not q.interrupted and q.ledger_status is r.LedgerStatus.MATCH


def test_fix3_existing_retry_sequencing_is_unchanged():
    # a retry that happened still needs a retryable first call, and the successful retry is still valid
    two = (attempt(status=r.AttemptStatus.RATE_LIMITED, error_code="provider_rate_limited", charged_tokens=0,
                   finished_at=TS_MID, **NO_USAGE), attempt(attempt_number=2, llm_started_at=TS_MID))
    first = call(result_kind=RK.RATE_LIMITED, error_code="provider_rate_limited", retry_after_ms=10, **NO_USAGE)
    answered("q01", attempts=two, provider_calls=(first, call(call_index=2, invocation_index=2, attempt_number=2)),
             db_started_attempts=2)
    assert not retry_then_refusal().interrupted


def test_module_is_pure():
    tree = ast.parse(MODULE_PATH.read_text(encoding="utf-8"))
    imported = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            imported |= {a.name.split(".")[0] for a in node.names}
        elif isinstance(node, ast.ImportFrom):
            imported.add(node.module)
    allowed = {"__future__", "collections.abc", "hashlib", "json", "math", "re", "types", "typing", "dataclasses",
               "datetime", "enum", "app.rag.evaluation.schema"}
    assert imported <= allowed
    calls = {n.func.id for n in ast.walk(tree) if isinstance(n, ast.Call) and isinstance(n.func, ast.Name)}
    assert "open" not in calls
