"""C11.1: the contract and schema of the full V1 RAG baseline report (dev split).

Pure data and validation: no database, no provider, no dataset file, no classifier. Every record is a frozen
dataclass whose field types are checked exactly (``bool`` is never an ``int``, sequences are tuples, floats are
finite). The run status is *derived* from the records (``derive_run_status``); a report whose stored status,
reasons, counters or ``is_v1_baseline`` disagree with the derivation is refused. Nothing here reads
``test.jsonl``: a report that claims it was read, or lists any file outside the dev-only set, is refused.

The abstention classifier is not part of this module. ``classifier_version``, ``pattern_table_sha256`` and
``normalization_version`` are plain metadata fields (``None`` until a classifier is frozen).
"""
from __future__ import annotations

import hashlib
import json
import math
import re
import types
import typing
from collections.abc import Mapping
from dataclasses import dataclass, fields, is_dataclass
from datetime import datetime, timezone
from enum import Enum
from typing import Any

from app.rag.evaluation.schema import SHA256_HEX_PATTERN, EvaluationDataError, Issue

REPORT_FORMAT = "c11.1-report-1"
REPORT_KIND = "rag_baseline_v1"
REPORT_LABEL = "Full V1 RAG baseline (dev split)"

PROVIDER_CALL_CAP = 48
MAX_CALLS_PER_QUESTION = 2
RETRY_AFTER_MAX_MS = 15_000  # chat_provider.RETRY_AFTER_MAX_MS
MARKER_MAX = 999  # ck_message_citations_marker_valid
TOP_K = 4
DEV_QUESTION_COUNT = 36
ANSWERABLE_COUNT = 26
UNANSWERABLE_COUNT = 10
BOOTSTRAP_RESAMPLES = 10_000
CONFIDENCE_LEVEL = 0.95
SCRATCH_FORBIDDEN_DB = "documind_db"
WITHHELD_FILES_NOT_PERFORMED = "not_performed"
ALLOWED_DATASET_FILES = frozenset({"dev.jsonl", "dataset.json", "freeze_record.json", "manifest.json"})

_TIMESTAMP = re.compile(r"\d{4}-\d{2}-\d{2}T\d{2}:\d{2}:\d{2}Z")
_GIT_COMMIT = re.compile(r"[0-9a-f]{40}")
_QUESTION_ID = re.compile(r"[A-Za-z0-9][A-Za-z0-9_.-]{0,63}")

ERROR_CODES = frozenset({
    "conversation_not_found", "no_context", "quota_exceeded", "provider_rate_limited", "provider_timeout",
    "provider_unavailable", "provider_rejected", "invalid_response", "lease_expired", "internal_error",
})

# ---------- enums (closed) ----------


class Section(str, Enum):
    ANSWERABLE = "answerable"
    UNANSWERABLE = "unanswerable"


class AttemptStatus(str, Enum):
    SUCCEEDED = "succeeded"
    FAILED_BEFORE_CALL = "failed_before_call"
    FAILED_WITH_USAGE = "failed_with_usage"
    RATE_LIMITED = "rate_limited"
    UNCERTAIN = "uncertain"
    ABANDONED = "abandoned"
    REJECTED = "rejected"


class ResultKind(str, Enum):
    COMPLETED = "completed"
    UNUSABLE = "unusable"
    RATE_LIMITED = "rate_limited"
    REJECTED = "rejected"
    UNCERTAIN = "uncertain"
    RAISED = "raised"


class RefusalReason(str, Enum):
    RUN_CAP = "run_cap"
    QUESTION_LIMIT = "question_limit"
    RUN_BUDGET = "run_budget"  # the run token budget could not accommodate the call's reservation


class CaptureStatus(str, Enum):
    VERIFIED = "verified"
    NO_CONTEXT_SUPPLIED = "no_context_supplied"
    UNVERIFIED_MISMATCH = "unverified_mismatch"
    UNVERIFIED_AMBIGUOUS = "unverified_ambiguous"
    UNVERIFIED_LOST = "unverified_lost"


class PipelineOutcome(str, Enum):
    ANSWERED = "answered"
    REPLAYED_SUCCESS = "replayed_success"
    REPLAYED_FAILURE = "replayed_failure"
    FAILED = "failed"
    IN_PROGRESS_ELSEWHERE = "in_progress_elsewhere"
    STOPPED = "stopped"
    NOT_FOUND = "not_found"
    INCONSISTENT = "inconsistent"


class OutcomeCategory(str, Enum):
    O1_PUBLISHED = "o1_published"
    O2_FAILED_NOT_GENERATED = "o2_failed_not_generated"
    O3_FAILED_GENERATED_UNPUBLISHED = "o3_failed_generated_unpublished"
    O4_UNCERTAIN = "o4_uncertain"
    O5_ANOMALY = "o5_anomaly"


class AbstentionClass(str, Enum):
    """Classifier categories of ``phrase_match_abstention_proxy``; not verified semantic labels."""

    ABSTAIN = "abstain"
    MIXED = "mixed"
    NONE = "none"


class ScriptProfile(str, Enum):
    DEVANAGARI = "devanagari"
    LATIN = "latin"
    MIXED = "mixed"
    OTHER = "other"
    NONE = "none"


class LedgerStatus(str, Enum):
    MATCH = "match"
    INTERRUPTED_ALLOWED = "interrupted_allowed"
    MISMATCH = "mismatch"


class RunStatus(str, Enum):
    COMPLETE = "complete"
    COMPLETE_WITH_UNVERIFIED_CONTEXT = "complete_with_unverified_context"
    INCOMPLETE = "incomplete"


class ReasonCode(str, Enum):
    CALL_CAP_REACHED = "call_cap_reached"
    HARNESS_REFUSAL = "harness_refusal"
    REFUSED_INVOCATION = "refused_invocation"
    JOURNAL_DB_MISMATCH = "journal_db_mismatch"
    UNCOMMITTED_RUNTIME_CODE = "uncommitted_runtime_code"
    LEDGER_MISMATCH = "ledger_mismatch"
    ANOMALY = "anomaly"
    UNVERIFIED_CONTEXT = "unverified_context"
    MISSING_QUESTIONS = "missing_questions"
    CORPUS_CHANGED = "corpus_changed"
    DUPLICATE_CALL = "duplicate_call"
    EARLY_STOP = "early_stop"
    CITATION_VIOLATION = "citation_violation"
    CLASSIFIER_METADATA_MISSING = "classifier_metadata_missing"
    INTERRUPTED_DISCREPANCY = "interrupted_discrepancy"


class MetricName(str, Enum):
    CONTEXT_HIT = "context_hit"
    CONTEXT_UNIT_RECALL = "context_unit_recall"
    CONTEXT_COVERAGE = "context_coverage"
    CITATION_VALIDITY = "citation_validity"
    CITATION_EVIDENCE_ALIGNMENT = "citation_evidence_alignment"
    CITATION_PRECISION = "citation_precision"
    ZERO_CITATION_RATE = "zero_citation_rate"
    PHRASE_MATCH_ABSTENTION_PROXY = "phrase_match_abstention_proxy"


class DescriptiveName(str, Enum):
    GENERATE_MS = "generate_ms"
    PIPELINE_WALL_MS = "pipeline_wall_ms"
    PROMPT_TOKENS = "prompt_tokens"
    COMPLETION_TOKENS = "completion_tokens"
    CHARGED_TOKENS = "charged_tokens"


class IntervalMethod(str, Enum):
    WILSON = "wilson"
    BOOTSTRAP = "bootstrap_mean"
    NONE = "none"


# the confidence-interval method each metric requires (C11 v4 metric definitions)
REQUIRED_INTERVAL_METHOD = {
    MetricName.CONTEXT_HIT: IntervalMethod.WILSON,
    MetricName.CONTEXT_UNIT_RECALL: IntervalMethod.BOOTSTRAP,
    MetricName.CONTEXT_COVERAGE: IntervalMethod.BOOTSTRAP,
    MetricName.CITATION_VALIDITY: IntervalMethod.NONE,
    MetricName.CITATION_EVIDENCE_ALIGNMENT: IntervalMethod.WILSON,
    MetricName.CITATION_PRECISION: IntervalMethod.BOOTSTRAP,
    MetricName.ZERO_CITATION_RATE: IntervalMethod.WILSON,
    MetricName.PHRASE_MATCH_ABSTENTION_PROXY: IntervalMethod.WILSON,
}


# the sections a metric is defined for (C11 v4): retrieval-quality and citation-precision metrics need gold
# evidence, so they exist for answerable questions only
_A, _AU = frozenset({Section.ANSWERABLE}), frozenset({Section.ANSWERABLE, Section.UNANSWERABLE})
ALLOWED_SECTIONS = {
    MetricName.CONTEXT_HIT: _A,
    MetricName.CONTEXT_UNIT_RECALL: _A,
    MetricName.CONTEXT_COVERAGE: _A,
    MetricName.CITATION_EVIDENCE_ALIGNMENT: _A,
    MetricName.CITATION_PRECISION: _A,
    MetricName.CITATION_VALIDITY: _AU,
    MetricName.ZERO_CITATION_RATE: _AU,
    MetricName.PHRASE_MATCH_ABSTENTION_PROXY: _AU,
}


# ---------- errors and primitive checks ----------

def _fail(code: str, location: str) -> EvaluationDataError:
    return EvaluationDataError([Issue(code, location, code.replace("_", " ").lower())])


def _is_hex(value: Any) -> bool:
    return type(value) is str and SHA256_HEX_PATTERN.fullmatch(value) is not None


def _check_ts(value: str, location: str) -> datetime:
    if _TIMESTAMP.fullmatch(value) is None:
        raise _fail("TIMESTAMP_INVALID", location)
    try:
        return datetime.strptime(value, "%Y-%m-%dT%H:%M:%SZ").replace(tzinfo=timezone.utc)  # noqa: UP017 - Python 3.10
    except ValueError:
        raise _fail("TIMESTAMP_INVALID", location) from None


def _conforms(value: Any, tp: Any) -> bool:
    origin = typing.get_origin(tp)
    if origin is typing.Union or origin is getattr(types, "UnionType", object()):
        return any(_conforms(value, arg) for arg in typing.get_args(tp))
    if tp is type(None):
        return value is None
    if origin is tuple:
        item = typing.get_args(tp)[0]
        return type(value) is tuple and all(_conforms(v, item) for v in value)
    if tp is bool:
        return type(value) is bool
    if tp is int:
        return type(value) is int
    if tp is float:
        return type(value) is float and math.isfinite(value)
    if tp is str:
        return type(value) is str
    if isinstance(tp, type) and issubclass(tp, Enum):
        return type(value) is tp
    if isinstance(tp, type) and is_dataclass(tp):
        return type(value) is tp
    return False


def _typecheck(obj: Any) -> None:
    hints = typing.get_type_hints(type(obj), globalns=globals())
    name = type(obj).__name__
    for f in fields(obj):
        if not _conforms(getattr(obj, f.name), hints[f.name]):
            raise _fail("FIELD_TYPE", f"{name}.{f.name}")


def _need(condition: bool, code: str, location: str) -> None:
    if not condition:
        raise _fail(code, location)


def _nonneg(*values: int | None) -> bool:
    return all(v is None or v >= 0 for v in values)


def _unique(values: tuple[Any, ...]) -> bool:
    return len(set(values)) == len(values)


# ---------- records ----------

@dataclass(frozen=True, slots=True)
class ModuleHash:
    module: str
    sha256: str

    def __post_init__(self) -> None:
        _typecheck(self)
        _need(bool(self.module) and _is_hex(self.sha256), "MODULE_HASH_INVALID", "ModuleHash")


# The code that produces a C11 run's records and report: the import closure of ``rag_driver``, ``rag_baseline``,
# ``rag_run_prep`` and ``rag_abstention`` (the classifier is injected into the driver, so it is not in the driver's
# own closure).
# ``tests/test_evaluation_rag_abstention_integration.py`` fails if this list goes stale. Listed names are modules;
# the pattern table is a data file and is listed apart.
C11_RUNTIME_MODULES = (
    "app.core.chat_config",
    "app.core.config",
    "app.core.database",
    "app.core.timing",
    "app.models",
    "app.models.chat_request",
    "app.models.chat_request_attempt",
    "app.models.chunk",
    "app.models.document",
    "app.models.message",
    "app.models.message_citation",
    "app.models.user",
    "app.rag",
    "app.rag.chat_answer_tags",
    "app.rag.chat_attempt_lifecycle",
    "app.rag.chat_attempt_start",
    "app.rag.chat_citations",
    "app.rag.chat_error_codes",
    "app.rag.chat_idempotency",
    "app.rag.chat_pipeline",
    "app.rag.chat_prompt",
    "app.rag.chat_provider",
    "app.rag.chat_quota_usage",
    "app.rag.chat_request_finalization",
    "app.rag.chat_request_registration",
    "app.rag.chunking",
    "app.rag.embedder",
    "app.rag.evaluation",
    "app.rag.evaluation.aggregation",
    "app.rag.evaluation.intervals",
    "app.rag.evaluation.metrics",
    "app.rag.evaluation.passages",
    "app.rag.evaluation.rag_abstention",
    "app.rag.evaluation.rag_baseline",
    "app.rag.evaluation.rag_capture",
    "app.rag.evaluation.rag_driver",
    "app.rag.evaluation.rag_metrics",
    "app.rag.evaluation.rag_report",
    "app.rag.evaluation.rag_run_controls",
    "app.rag.evaluation.rag_run_prep",
    "app.rag.evaluation.schema",
    "app.rag.evaluation.statistics",
    "app.rag.evaluation.structure",
    "app.rag.indexing",
    "app.rag.indexing_service",
    "app.rag.pdf_pages",
    "app.rag.retrieval",
    "app.rag.text_boundaries",
    "app.rag.token_offsets",
)
# Data files that change a run's behaviour. Hashed like the modules (CRLF/CR normalised to LF); the ``ModuleHash``
# name is the repo-relative path. ``RagRunIdentity.pattern_table_sha256`` additionally records the canonical hash.
C11_RUNTIME_ARTIFACTS = ("app/rag/evaluation/rag_abstention_patterns.json",)
# The preflight's own implementation, the runner that orchestrates it and the dataset gate it relies on. They are not run code, so they are NOT part of
# the code identity (their import closure would add the dataset and labelling modules to it); they are bound separately:
# the preflight records one digest over them and the execution gate recomputes it before the first provider call.
C11_GATE_FILES = ("app/rag/evaluation/freeze_binding.py", "app/rag/evaluation/rag_preflight.py",
                  "app/rag/evaluation/rag_runner.py", "app/rag/evaluation/runner_inputs.py")


def combine_module_hashes(hashes: tuple[ModuleHash, ...]) -> str:
    """Same combination as ``report.combine_identity``: sorted ``module<TAB>digest<LF>`` lines, SHA-256."""
    text = "".join(f"{h.module}\t{h.sha256}\n" for h in sorted(hashes, key=lambda h: h.module))
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


@dataclass(frozen=True, slots=True)
class RagRunIdentity:
    run_id: str
    started_at: str
    finished_at: str
    # dataset (dev only)
    dataset_version: str
    freeze_record_sha256: str
    dev_file_sha256: str
    dataset_json_sha256: str
    manifest_sha256: str
    canonical_manifest_hash: str
    dev_label_binding_hash: str
    split: str
    test_split_read: bool
    dataset_files_read: tuple[str, ...]
    question_ids: tuple[str, ...]
    answerable_count: int
    unanswerable_count: int
    # reproducibility
    git_commit: str
    tracked_tree_clean: bool
    index_clean: bool
    untracked_runtime_files: tuple[str, ...]
    withheld_files_check: str  # never a claim of verification: the only value today is WITHHELD_FILES_NOT_PERFORMED
    runtime_module_hashes: tuple[ModuleHash, ...]
    code_identity_sha256: str
    python_version: str
    # environment
    corpus_fingerprint_before: str
    corpus_fingerprint_after: str
    embedder_signature: str
    indexed_signature: str
    backup_id: str
    backup_sha256: str
    scratch_database_name: str
    # chat and run settings
    model: str
    top_k: int
    prompt_token_budget: int
    max_completion_tokens: int
    provider_timeout_seconds: int
    lease_seconds: int
    daily_token_limit: int
    system_prompt_sha256: str
    bootstrap_seed: int
    bootstrap_resamples: int
    confidence_level: float
    pacing_seconds: float
    circuit_breaker_threshold: int
    idempotency_key_scheme: str
    # classifier metadata (None until a classifier is frozen)
    classifier_version: str | None
    pattern_table_sha256: str | None
    normalization_version: str | None

    def __post_init__(self) -> None:
        _typecheck(self)
        for name in ("freeze_record_sha256", "dev_file_sha256", "dataset_json_sha256", "manifest_sha256",
                     "canonical_manifest_hash", "dev_label_binding_hash", "code_identity_sha256",
                     "corpus_fingerprint_before", "corpus_fingerprint_after", "backup_sha256",
                     "system_prompt_sha256"):
            _need(_is_hex(getattr(self, name)), "HASH_INVALID", f"identity.{name}")
        _need(self.pattern_table_sha256 is None or _is_hex(self.pattern_table_sha256), "HASH_INVALID",
              "identity.pattern_table_sha256")
        started = _check_ts(self.started_at, "identity.started_at")
        finished = _check_ts(self.finished_at, "identity.finished_at")
        _need(finished >= started, "TIMESTAMP_ORDER", "identity.finished_at")
        _need(bool(self.run_id) and bool(self.dataset_version) and bool(self.model), "FIELD_EMPTY", "identity")
        _need(self.split == "dev", "SPLIT_NOT_DEV", "identity.split")
        _need(self.test_split_read is False, "TEST_SPLIT_READ", "identity.test_split_read")
        _need(set(self.dataset_files_read) <= ALLOWED_DATASET_FILES and _unique(self.dataset_files_read),
              "DATASET_FILE_NOT_ALLOWED", "identity.dataset_files_read")
        _need(len(self.question_ids) == DEV_QUESTION_COUNT and _unique(self.question_ids)
              and all(_QUESTION_ID.fullmatch(q) for q in self.question_ids), "QUESTION_IDS_INVALID",
              "identity.question_ids")
        _need(self.answerable_count == ANSWERABLE_COUNT and self.unanswerable_count == UNANSWERABLE_COUNT,
              "SECTION_COUNTS", "identity")
        _need(_GIT_COMMIT.fullmatch(self.git_commit) is not None, "GIT_COMMIT_INVALID", "identity.git_commit")
        _need(bool(self.runtime_module_hashes) and _unique(tuple(h.module for h in self.runtime_module_hashes)),
              "MODULE_HASHES_INVALID", "identity.runtime_module_hashes")
        _need(self.code_identity_sha256 == combine_module_hashes(self.runtime_module_hashes),
              "CODE_IDENTITY_MISMATCH", "identity.code_identity_sha256")
        _need(bool(self.python_version) and bool(self.scratch_database_name)
              and self.scratch_database_name != SCRATCH_FORBIDDEN_DB, "SCRATCH_DB_INVALID", "identity")
        _need(self.withheld_files_check == WITHHELD_FILES_NOT_PERFORMED, "WITHHELD_CHECK_INVALID",
              "identity.withheld_files_check")
        _need(self.top_k == TOP_K, "TOP_K_INVALID", "identity.top_k")
        _need(self.prompt_token_budget > 0 and self.max_completion_tokens > 0 and self.lease_seconds > 0
              and self.provider_timeout_seconds > 0 and self.daily_token_limit > 0, "SETTING_INVALID", "identity")
        _need(self.bootstrap_resamples == BOOTSTRAP_RESAMPLES and self.confidence_level == CONFIDENCE_LEVEL,
              "STATISTICS_SETTING_INVALID", "identity")
        _need(self.pacing_seconds >= 0 and self.circuit_breaker_threshold >= 1 and bool(self.idempotency_key_scheme),
              "SETTING_INVALID", "identity.pacing")

    @property
    def classifier_metadata_complete(self) -> bool:
        return (bool(self.classifier_version) and self.pattern_table_sha256 is not None
                and bool(self.normalization_version))


@dataclass(frozen=True, slots=True)
class AttemptRecord:
    """One persisted attempt row; mirrors the DB CHECK constraints of ``chat_request_attempts``."""

    attempt_number: int
    status: AttemptStatus
    reserved_tokens: int
    prompt_tokens: int | None
    completion_tokens: int | None
    charged_tokens: int
    error_code: str | None
    llm_started_at: str | None
    finished_at: str  # NOT NULL for every terminal attempt: ck_..._finished_at_consistent (NULL iff running)

    def __post_init__(self) -> None:
        _typecheck(self)
        s = self.status
        _need(self.attempt_number >= 1 and self.reserved_tokens > 0 and _nonneg(
            self.prompt_tokens, self.completion_tokens, self.charged_tokens), "ATTEMPT_NUMBERS", "attempt")
        _need((self.prompt_tokens is None) == (self.completion_tokens is None), "ATTEMPT_USAGE_PAIR", "attempt")
        has_usage = self.prompt_tokens is not None
        _need((self.error_code is None) == (s is AttemptStatus.SUCCEEDED), "ATTEMPT_ERROR_CODE", "attempt")
        _need(self.error_code is None or self.error_code in ERROR_CODES, "ATTEMPT_ERROR_CODE", "attempt")
        started_expected = s not in (AttemptStatus.FAILED_BEFORE_CALL, AttemptStatus.ABANDONED)
        _need((self.llm_started_at is not None) == started_expected, "ATTEMPT_STARTED_AT", "attempt")
        finished = _check_ts(self.finished_at, "attempt.finished_at")
        if self.llm_started_at is not None:
            # The DB does not constrain this order; it is a logical invariant of one attempt.
            _need(_check_ts(self.llm_started_at, "attempt.llm_started_at") <= finished, "ATTEMPT_TIME_ORDER", "attempt")
        if s is AttemptStatus.SUCCEEDED:
            expected = (self.prompt_tokens + self.completion_tokens) if has_usage else self.reserved_tokens
        elif s is AttemptStatus.FAILED_WITH_USAGE:
            _need(has_usage, "ATTEMPT_CHARGE", "attempt")
            expected = self.prompt_tokens + self.completion_tokens
        elif s is AttemptStatus.UNCERTAIN:
            _need(not has_usage, "ATTEMPT_CHARGE", "attempt")
            expected = self.reserved_tokens
        else:
            _need(not has_usage, "ATTEMPT_CHARGE", "attempt")
            expected = 0
        _need(self.charged_tokens == expected, "ATTEMPT_CHARGE", "attempt")


# error codes a ProviderResult of each kind may carry (chat_provider._ERROR_CODES_BY_KIND)
_RESULT_ERRORS = {
    ResultKind.COMPLETED: frozenset(),
    ResultKind.UNUSABLE: frozenset({"invalid_response"}),
    ResultKind.RATE_LIMITED: frozenset({"provider_rate_limited"}),
    ResultKind.REJECTED: frozenset({"provider_rejected", "provider_unavailable"}),
    ResultKind.UNCERTAIN: frozenset({"provider_timeout", "provider_unavailable"}),
    ResultKind.RAISED: frozenset(),  # the provider raised: there is no result, hence no code
}


@dataclass(frozen=True, slots=True)
class ProviderCallRecord:
    """A call that actually reached the underlying provider (a started call, never a refusal).

    ``invocation_index`` orders every wrapper invocation of the question (calls and refusals share one
    sequence); ``attempt_number`` names the DB attempt that this call started. ``result_kind`` and the
    fields after it mirror ``chat_provider.ProviderResult``; ``RAISED`` is a provider exception.
    """

    call_index: int
    invocation_index: int
    attempt_number: int
    result_kind: ResultKind
    error_code: str | None
    prompt_tokens: int | None
    completion_tokens: int | None
    generate_ms: int
    system_sha256: str
    user_sha256: str
    retry_after_ms: int | None
    raised_class: str | None

    def __post_init__(self) -> None:
        _typecheck(self)
        kind = self.result_kind
        _need(1 <= self.call_index <= MAX_CALLS_PER_QUESTION and self.invocation_index >= 1
              and self.attempt_number >= 1 and self.generate_ms >= 0
              and _nonneg(self.prompt_tokens, self.completion_tokens, self.retry_after_ms),
              "CALL_NUMBERS", "provider_call")
        _need((self.prompt_tokens is None) == (self.completion_tokens is None), "CALL_USAGE_PAIR", "provider_call")
        _need(_is_hex(self.system_sha256) and _is_hex(self.user_sha256), "HASH_INVALID", "provider_call")
        # error code: exactly the codes the adapter contract allows for this kind
        allowed = _RESULT_ERRORS[kind]
        _need(self.error_code in allowed if allowed else self.error_code is None, "CALL_ERROR_CODE", "provider_call")
        # usage: only completed / unusable results carry it
        _need(self.prompt_tokens is None or kind in (ResultKind.COMPLETED, ResultKind.UNUSABLE), "CALL_USAGE",
              "provider_call")
        # retry-after: only rate-limited results, within the adapter's range
        _need(self.retry_after_ms is None
              or (kind is ResultKind.RATE_LIMITED and self.retry_after_ms <= RETRY_AFTER_MAX_MS),
              "CALL_RETRY_AFTER", "provider_call")
        # raised_class: exactly for a provider exception
        _need((self.raised_class is not None and bool(self.raised_class)) == (kind is ResultKind.RAISED),
              "CALL_RAISED_CLASS", "provider_call")


@dataclass(frozen=True, slots=True)
class RefusedInvocation:
    """A wrapper invocation refused before reaching the provider. The wrapper answers it with a REJECTED
    ``provider_rejected`` result, so it started (and rejected) the DB attempt ``attempt_number``."""

    invocation_index: int
    attempt_number: int
    reason: RefusalReason

    def __post_init__(self) -> None:
        _typecheck(self)
        _need(self.invocation_index >= 1 and self.attempt_number >= 1, "REFUSAL_INDEX", "refused_invocation")


@dataclass(frozen=True, slots=True)
class ContextSource:
    marker: int
    chunk_id: int
    document_id: int
    corpus_key: str
    chunk_index: int
    start_offset: int
    end_offset: int
    page_start: int | None
    page_end: int | None
    source_version: int
    source_sha256: str  # the document source hash (RetrievedChunk.source_sha256), not the chunk text hash
    chunk_text_sha256: str
    span_sha256: str

    def __post_init__(self) -> None:
        _typecheck(self)
        _need(1 <= self.marker <= MARKER_MAX and self.chunk_id >= 0 and self.document_id >= 0
              and self.chunk_index >= 0 and 0 <= self.start_offset < self.end_offset and self.source_version >= 1
              and bool(self.corpus_key), "SOURCE_NUMBERS", "context_source")
        _need((self.page_start is None) == (self.page_end is None)
              and (self.page_start is None or 1 <= self.page_start <= self.page_end), "SOURCE_PAGES",
              "context_source")
        _need(_is_hex(self.source_sha256) and _is_hex(self.chunk_text_sha256) and _is_hex(self.span_sha256),
              "HASH_INVALID", "context_source")


@dataclass(frozen=True, slots=True)
class CaptureRecord:
    status: CaptureStatus
    rebuilt_equals_captured: bool | None
    identity_ambiguous: bool
    sources: tuple[ContextSource, ...]
    dropped_chunk_ids: tuple[int, ...]
    estimated_prompt_tokens: int | None

    def __post_init__(self) -> None:
        _typecheck(self)
        st = self.status
        _need(len(self.sources) <= TOP_K, "CAPTURE_SOURCES", "capture")
        _need(tuple(s.marker for s in self.sources) == tuple(range(1, len(self.sources) + 1)),
              "CAPTURE_MARKERS", "capture")
        _need(_unique(tuple(s.chunk_id for s in self.sources)) and _unique(self.dropped_chunk_ids)
              and not set(self.dropped_chunk_ids) & {s.chunk_id for s in self.sources}, "CAPTURE_CHUNKS", "capture")
        _need(_nonneg(self.estimated_prompt_tokens), "CAPTURE_TOKENS", "capture")
        if st is CaptureStatus.VERIFIED:
            ok = (self.rebuilt_equals_captured is True and not self.identity_ambiguous
                  and 1 <= len(self.sources) <= TOP_K and self.estimated_prompt_tokens is not None)
        elif st is CaptureStatus.NO_CONTEXT_SUPPLIED:
            ok = (self.rebuilt_equals_captured is None and not self.identity_ambiguous and not self.sources
                  and not self.dropped_chunk_ids and self.estimated_prompt_tokens is None)
        elif st is CaptureStatus.UNVERIFIED_MISMATCH:
            ok = self.rebuilt_equals_captured is False and not self.identity_ambiguous
        elif st is CaptureStatus.UNVERIFIED_AMBIGUOUS:
            ok = self.identity_ambiguous
        else:  # UNVERIFIED_LOST
            ok = (self.rebuilt_equals_captured is None and not self.identity_ambiguous and not self.sources)
        _need(ok, "CAPTURE_INVARIANT", f"capture.{st.value}")


@dataclass(frozen=True, slots=True)
class CitationRecord:
    """The ``message_citations`` snapshot of one persisted citation (same identity columns as the table)."""

    ordinal: int
    marker: int
    chunk_id: int
    document_id: int
    chunk_index: int
    start_offset: int
    end_offset: int
    page_start: int | None
    page_end: int | None
    span_sha256: str
    source_version: int
    source_sha256: str

    def __post_init__(self) -> None:
        _typecheck(self)
        _need(self.ordinal >= 1 and 1 <= self.marker <= MARKER_MAX and self.chunk_id >= 0 and self.document_id >= 0
              and self.chunk_index >= 0 and 0 <= self.start_offset < self.end_offset and self.source_version >= 1,
              "CITATION_NUMBERS", "citation")
        _need((self.page_start is None) == (self.page_end is None)
              and (self.page_start is None or 1 <= self.page_start <= self.page_end), "CITATION_PAGES", "citation")
        _need(_is_hex(self.span_sha256) and _is_hex(self.source_sha256), "HASH_INVALID", "citation")

    def matches(self, source: ContextSource) -> bool:
        """Every snapshot column equals the captured source under the same marker."""
        return (self.marker, self.chunk_id, self.document_id, self.chunk_index, self.start_offset,
                self.end_offset, self.page_start, self.page_end, self.span_sha256, self.source_version,
                self.source_sha256) == (
            source.marker, source.chunk_id, source.document_id, source.chunk_index, source.start_offset,
            source.end_offset, source.page_start, source.page_end, source.span_sha256, source.source_version,
            source.source_sha256)


def derive_outcome_category(outcome: PipelineOutcome, final: AttemptStatus | None,
                            harness_refusal: bool) -> OutcomeCategory:
    if harness_refusal:
        return OutcomeCategory.O5_ANOMALY
    if outcome is PipelineOutcome.ANSWERED and final is AttemptStatus.SUCCEEDED:
        return OutcomeCategory.O1_PUBLISHED
    if outcome in (PipelineOutcome.FAILED, PipelineOutcome.REPLAYED_FAILURE):
        if final is AttemptStatus.UNCERTAIN:
            return OutcomeCategory.O4_UNCERTAIN
        if final is AttemptStatus.FAILED_WITH_USAGE:
            return OutcomeCategory.O3_FAILED_GENERATED_UNPUBLISHED
        if final in (AttemptStatus.FAILED_BEFORE_CALL, AttemptStatus.ABANDONED, AttemptStatus.REJECTED,
                     AttemptStatus.RATE_LIMITED):
            return OutcomeCategory.O2_FAILED_NOT_GENERATED
    return OutcomeCategory.O5_ANOMALY


def derive_ledger_status(db_started: int, started: int, refused: int, interrupted: bool) -> tuple[LedgerStatus, int]:
    """(status, started_without_invocation). DB attempts with ``llm_started_at`` must equal journal
    started + refused; a surplus is allowed only for a question flagged interrupted."""
    diff = db_started - (started + refused)
    if diff == 0:
        return LedgerStatus.MATCH, 0
    if diff > 0 and interrupted:
        return LedgerStatus.INTERRUPTED_ALLOWED, diff
    return LedgerStatus.MISMATCH, max(diff, 0)


_PUBLISH_FAILURE_CODES = frozenset({"invalid_response", "internal_error"})


def _call_matches_attempt(call: ProviderCallRecord, attempt: AttemptRecord) -> bool:
    """Which attempt status/code/usage the pipeline persists for a provider outcome (chat_pipeline.settle)."""
    kind, status = call.result_kind, attempt.status
    usage = (call.prompt_tokens, call.completion_tokens)
    same_usage = usage == (attempt.prompt_tokens, attempt.completion_tokens)
    if kind is ResultKind.COMPLETED:  # published, or the publish step failed after generation
        if status is AttemptStatus.SUCCEEDED:
            return same_usage
        if status is AttemptStatus.FAILED_WITH_USAGE:
            return call.prompt_tokens is not None and same_usage and attempt.error_code in _PUBLISH_FAILURE_CODES
        return (status is AttemptStatus.UNCERTAIN and call.prompt_tokens is None
                and attempt.error_code in _PUBLISH_FAILURE_CODES)
    if kind is ResultKind.UNUSABLE:  # usage -> failed_with_usage; none -> uncertain
        wanted = AttemptStatus.FAILED_WITH_USAGE if call.prompt_tokens is not None else AttemptStatus.UNCERTAIN
        return status is wanted and same_usage and attempt.error_code == "invalid_response"
    if kind is ResultKind.RATE_LIMITED:
        return status is AttemptStatus.RATE_LIMITED and attempt.error_code == "provider_rate_limited"
    if kind is ResultKind.REJECTED:
        return status is AttemptStatus.REJECTED and attempt.error_code == call.error_code
    if kind is ResultKind.UNCERTAIN:
        return status is AttemptStatus.UNCERTAIN and attempt.error_code == call.error_code
    return status is AttemptStatus.UNCERTAIN and attempt.error_code == "internal_error"  # RAISED


@dataclass(frozen=True, slots=True)
class QuestionRecord:
    question_id: str
    section: Section
    query_language: str
    retrieval_type: str
    chat_request_id: str
    idempotency_key: str
    pipeline_outcome: PipelineOutcome
    outcome_category: OutcomeCategory
    error_code: str | None
    failure_kind: str | None
    final_attempt_status: AttemptStatus | None
    attempts: tuple[AttemptRecord, ...]
    provider_calls: tuple[ProviderCallRecord, ...]
    refused_invocations: tuple[RefusedInvocation, ...]
    capture: CaptureRecord
    pipeline_wall_ms: int
    retry_sleep_ms: int
    raw_answer_sha256: str | None
    raw_answer_chars: int | None
    published_answer_sha256: str | None
    published_answer_chars: int | None
    invalid_marker_count: int
    citations: tuple[CitationRecord, ...]
    abstention_class: AbstentionClass | None
    weak_match_only: bool
    abstention_pattern_ids: tuple[str, ...]
    answer_script_profile: ScriptProfile
    ledger_status: LedgerStatus
    harness_refusal: bool
    db_started_attempts: int
    started_without_invocation: int
    interrupted: bool

    def __post_init__(self) -> None:
        _typecheck(self)
        q = "question"
        _need(_QUESTION_ID.fullmatch(self.question_id) is not None and bool(self.chat_request_id)
              and bool(self.idempotency_key) and bool(self.query_language), "QUESTION_IDENTITY", q)
        _need(self.retrieval_type == "A", "RETRIEVAL_TYPE", q)
        _need(self.error_code is None or self.error_code in ERROR_CODES, "QUESTION_ERROR_CODE", q)
        _need(_nonneg(self.pipeline_wall_ms, self.retry_sleep_ms, self.raw_answer_chars,
                      self.published_answer_chars, self.invalid_marker_count, self.db_started_attempts,
                      self.started_without_invocation), "QUESTION_NUMBERS", q)
        # attempts
        _need(tuple(a.attempt_number for a in self.attempts) == tuple(range(1, len(self.attempts) + 1)),
              "ATTEMPT_SEQUENCE", q)
        for earlier, later in zip(self.attempts, self.attempts[1:], strict=False):  # one attempt runs at a time
            begins = later.llm_started_at or later.finished_at
            _need(_check_ts(earlier.finished_at, "attempt.finished_at") <= _check_ts(begins, "attempt"),
                  "ATTEMPT_TIME_ORDER", q)
        final = self.attempts[-1].status if self.attempts else None
        _need(self.final_attempt_status is final, "FINAL_ATTEMPT_STATUS", q)
        # calls
        started, refused = len(self.provider_calls), len(self.refused_invocations)
        _need(tuple(c.call_index for c in self.provider_calls) == tuple(range(1, started + 1))
              and started <= MAX_CALLS_PER_QUESTION, "CALL_SEQUENCE", q)
        _need(self.harness_refusal is (refused > 0), "HARNESS_REFUSAL_FLAG", q)
        _need(len({(c.system_sha256, c.user_sha256) for c in self.provider_calls}) <= 1, "PROMPT_IDENTITY", q)
        self._reconcile_invocations()
        # capture <-> calls
        _need((self.capture.status is CaptureStatus.NO_CONTEXT_SUPPLIED) == (started == 0), "CAPTURE_VS_CALLS", q)
        # ledger
        _need(self.db_started_attempts == sum(a.llm_started_at is not None for a in self.attempts),
              "DB_STARTED_ATTEMPTS", q)
        status, extra = derive_ledger_status(self.db_started_attempts, started, refused, self.interrupted)
        _need(self.ledger_status is status and self.started_without_invocation == extra, "LEDGER_STATUS", q)
        # outcome
        _need(self.outcome_category is derive_outcome_category(
            self.pipeline_outcome, self.final_attempt_status, self.harness_refusal), "OUTCOME_CATEGORY", q)
        published = self.outcome_category is OutcomeCategory.O1_PUBLISHED
        _need((self.published_answer_sha256 is not None) == published
              and (self.published_answer_chars is not None) == published, "PUBLISHED_ANSWER", q)
        for digest, chars in ((self.raw_answer_sha256, self.raw_answer_chars),
                              (self.published_answer_sha256, self.published_answer_chars)):
            _need((digest is None) == (chars is None) and (digest is None or _is_hex(digest)), "ANSWER_HASH", q)
        _need(not published or self.raw_answer_sha256 is not None, "RAW_ANSWER_MISSING", q)
        # citations
        _need(published or not self.citations, "CITATIONS_UNPUBLISHED", q)
        _need(tuple(c.ordinal for c in self.citations) == tuple(range(1, len(self.citations) + 1))
              and _unique(tuple(c.marker for c in self.citations)), "CITATION_SEQUENCE", q)
        # abstention proxy
        _need((self.abstention_class is not None) == published, "ABSTENTION_PRESENCE", q)
        _need(_unique(self.abstention_pattern_ids), "ABSTENTION_PATTERNS", q)
        n_cit = len(self.citations)
        if self.weak_match_only:
            _need(self.abstention_class is AbstentionClass.NONE and bool(self.abstention_pattern_ids),
                  "ABSTENTION_WEAK", q)
        if self.abstention_class is AbstentionClass.ABSTAIN:
            _need(n_cit == 0 and bool(self.abstention_pattern_ids) and not self.weak_match_only,
                  "ABSTENTION_ABSTAIN", q)
        elif self.abstention_class is AbstentionClass.MIXED:
            _need(n_cit >= 1 and bool(self.abstention_pattern_ids) and not self.weak_match_only,
                  "ABSTENTION_MIXED", q)
        elif self.abstention_class is AbstentionClass.NONE:
            _need(self.weak_match_only or not self.abstention_pattern_ids, "ABSTENTION_NONE", q)
        else:
            _need(not self.weak_match_only and not self.abstention_pattern_ids
                  and self.answer_script_profile is ScriptProfile.NONE, "ABSTENTION_ABSENT", q)

    def _reconcile_invocations(self) -> None:
        """Calls and refusals form one invocation sequence 1..n; each maps to its own DB-started attempt, in
        order, with a compatible status; a later invocation exists only after a retryable rate limit."""
        q = "question.invocations"
        kinds: dict[int, tuple[ProviderCallRecord | None, RefusedInvocation | None]] = {}
        for c in self.provider_calls:
            kinds[c.invocation_index] = (c, None)
        for rf in self.refused_invocations:
            _need(rf.invocation_index not in kinds, "INVOCATION_SEQUENCE", q)
            kinds[rf.invocation_index] = (None, rf)
        _need(sorted(kinds) == list(range(1, len(kinds) + 1)), "INVOCATION_SEQUENCE", q)
        _need(tuple(c.invocation_index for c in self.provider_calls)
              == tuple(sorted(c.invocation_index for c in self.provider_calls)), "INVOCATION_SEQUENCE", q)
        by_number = {a.attempt_number: a for a in self.attempts}
        previous_attempt = 0
        for position in range(1, len(kinds) + 1):
            call_rec, refusal = kinds[position]
            number = call_rec.attempt_number if call_rec else refusal.attempt_number
            attempt_rec = by_number.get(number)
            _need(attempt_rec is not None and attempt_rec.llm_started_at is not None, "INVOCATION_ATTEMPT", q)
            _need(number > previous_attempt, "INVOCATION_ATTEMPT_ORDER", q)  # also: one invocation per attempt
            previous_attempt = number
            if call_rec is not None:
                _need(_call_matches_attempt(call_rec, attempt_rec), "CALL_ATTEMPT_MISMATCH", q)
            else:
                _need(attempt_rec.status is AttemptStatus.REJECTED and attempt_rec.error_code == "provider_rejected",
                      "REFUSAL_ATTEMPT_MISMATCH", q)
                if refusal.reason is RefusalReason.QUESTION_LIMIT:
                    earlier = sum(1 for c in self.provider_calls if c.invocation_index < position)
                    _need(earlier == MAX_CALLS_PER_QUESTION, "REFUSAL_REASON", q)
            retryable = (call_rec is not None and call_rec.result_kind is ResultKind.RATE_LIMITED
                         and call_rec.retry_after_ms is not None)
            if position < len(kinds):  # the pipeline retries only a rate limit that carried a retry-after
                _need(retryable, "RETRY_SEQUENCE", q)
            elif position == 1 and retryable:
                # The first rate limit with a retry-after is always retried; ending here needs the existing
                # ``interrupted`` explanation. A rate-limited retry (position 2) may end the question.
                _need(self.interrupted, "RETRY_NOT_PERFORMED", q)

    @property
    def citation_violations(self) -> int:
        """Persisted citations that do not match a verified captured source (derived, not refused)."""
        if self.capture.status is not CaptureStatus.VERIFIED:
            return 0
        by_marker = {s.marker: s for s in self.capture.sources}
        bad = 0
        for c in self.citations:
            src = by_marker.get(c.marker)
            if src is None or not c.matches(src):
                bad += 1
        return bad


@dataclass(frozen=True, slots=True)
class CallCounters:
    provider_call_cap: int
    wrapper_invocations: int
    provider_calls_started: int
    refused_invocations: int

    def __post_init__(self) -> None:
        _typecheck(self)
        _need(self.provider_call_cap == PROVIDER_CALL_CAP, "CALL_CAP", "counters")
        _need(_nonneg(self.wrapper_invocations, self.provider_calls_started, self.refused_invocations),
              "COUNTER_NUMBERS", "counters")
        _need(self.wrapper_invocations == self.provider_calls_started + self.refused_invocations,
              "COUNTER_SUM", "counters")
        _need(self.provider_calls_started <= self.provider_call_cap, "CALL_CAP_EXCEEDED", "counters")


@dataclass(frozen=True, slots=True)
class MetricEntry:
    """One metric over one section (answerable or unanswerable); sections are never pooled."""

    name: MetricName
    section: Section
    numerator: int
    denominator: int
    value: float | None
    ci_low: float | None
    ci_high: float | None
    interval_method: IntervalMethod
    n_contributing: int | None
    n_published_without_citation: int | None
    n_not_published: int | None

    def __post_init__(self) -> None:
        _typecheck(self)
        _need(self.section in ALLOWED_SECTIONS[self.name], "METRIC_SECTION", "metric")
        _need(self.numerator >= 0 and self.denominator >= 0 and _nonneg(
            self.n_contributing, self.n_published_without_citation, self.n_not_published), "METRIC_NUMBERS", "metric")
        bounds = (self.value, self.ci_low, self.ci_high)
        _need(all(b is None or 0.0 <= b <= 1.0 for b in bounds), "METRIC_RANGE", "metric")
        _need((self.value is None) == (self.denominator == 0 or self.name is MetricName.CITATION_PRECISION
                                       and self.n_contributing == 0), "METRIC_VALUE_PRESENCE", "metric")
        _need((self.ci_low is None) == (self.ci_high is None)
              and (self.ci_low is None) == (self.interval_method is IntervalMethod.NONE), "METRIC_INTERVAL",
              "metric")
        _need(self.value is not None or self.ci_low is None, "METRIC_INTERVAL_WITHOUT_VALUE", "metric")
        if self.value is not None and self.ci_low is not None:
            _need(self.ci_low <= self.value <= self.ci_high, "METRIC_INTERVAL_ORDER", "metric")
        if self.name is MetricName.CITATION_PRECISION:
            _need(self.n_contributing is not None and self.n_published_without_citation is not None
                  and self.n_not_published is not None, "PRECISION_COUNTS", "metric")
        _need(self.name is MetricName.CITATION_PRECISION or self.numerator <= self.denominator, "METRIC_RATIO",
              "metric")
        # Fix 2: a computed value carries exactly the interval method its metric requires (never coerced);
        # an absent value (zero denominator, no contributing question) carries no interval at all.
        wanted = REQUIRED_INTERVAL_METHOD[self.name] if self.value is not None else IntervalMethod.NONE
        _need(self.interval_method is wanted, "METRIC_INTERVAL_METHOD", "metric")


@dataclass(frozen=True, slots=True)
class DescriptiveEntry:
    """Latency and token usage: descriptive only, no interval and no threshold."""

    name: DescriptiveName
    n: int
    mean: float | None
    median: float | None
    minimum: float | None
    maximum: float | None

    def __post_init__(self) -> None:
        _typecheck(self)
        stats = (self.mean, self.median, self.minimum, self.maximum)
        _need(self.n >= 0 and all((v is None) == (self.n == 0) for v in stats), "DESCRIPTIVE_PRESENCE", "descriptive")
        _need(all(v is None or v >= 0 for v in stats), "DESCRIPTIVE_RANGE", "descriptive")
        if self.n:
            _need(self.minimum <= self.median <= self.maximum and self.minimum <= self.mean <= self.maximum,
                  "DESCRIPTIVE_ORDER", "descriptive")


@dataclass(frozen=True, slots=True)
class EvidenceRef:
    """The evidence file stays outside Git; the report carries only its identity."""

    sha256: str
    byte_size: int
    record_count: int

    def __post_init__(self) -> None:
        _typecheck(self)
        # Only what the contract guarantees: a non-empty file, and one newline-terminated record per count.
        # The record count is not tied to the number of questions (the journal holds events, not questions).
        _need(_is_hex(self.sha256) and self.byte_size > 0 and 0 <= self.record_count <= self.byte_size,
              "EVIDENCE_REF", "evidence")


@dataclass(frozen=True, slots=True)
class RunIntegrity:
    early_stop: bool
    duplicate_call_audit_passed: bool

    def __post_init__(self) -> None:
        _typecheck(self)


# ---------- run status derivation ----------

def derive_counters(questions: tuple[QuestionRecord, ...]) -> CallCounters:
    started = sum(len(q.provider_calls) for q in questions)
    refused = sum(len(q.refused_invocations) for q in questions)
    return CallCounters(PROVIDER_CALL_CAP, started + refused, started, refused)


def derive_run_status(identity: RagRunIdentity, questions: tuple[QuestionRecord, ...], integrity: RunIntegrity,
                      ) -> tuple[RunStatus, tuple[ReasonCode, ...]]:
    """The run status and its reasons, computed only from the records. Failed and uncertain questions do not
    make a run incomplete; anomalies, refusals, unverified contexts and integrity failures do."""
    counters = derive_counters(questions)
    reasons: set[ReasonCode] = set()
    if {q.question_id for q in questions} != set(identity.question_ids):
        reasons.add(ReasonCode.MISSING_QUESTIONS)
    if counters.provider_calls_started >= PROVIDER_CALL_CAP and ReasonCode.MISSING_QUESTIONS in reasons:
        reasons.add(ReasonCode.CALL_CAP_REACHED)
    if any(r.reason is RefusalReason.RUN_CAP for q in questions for r in q.refused_invocations):
        reasons.add(ReasonCode.CALL_CAP_REACHED)
    if counters.refused_invocations:
        reasons.add(ReasonCode.REFUSED_INVOCATION)
    if any(q.harness_refusal for q in questions):
        reasons.add(ReasonCode.HARNESS_REFUSAL)
    if any(q.ledger_status is LedgerStatus.MISMATCH for q in questions):
        reasons.update((ReasonCode.LEDGER_MISMATCH, ReasonCode.JOURNAL_DB_MISMATCH))
    if any(q.started_without_invocation > 0 for q in questions):
        reasons.add(ReasonCode.INTERRUPTED_DISCREPANCY)  # an unexplained started attempt: never COMPLETE
    if any(q.outcome_category is OutcomeCategory.O5_ANOMALY for q in questions):
        reasons.add(ReasonCode.ANOMALY)
    if any(q.capture.status not in (CaptureStatus.VERIFIED, CaptureStatus.NO_CONTEXT_SUPPLIED) for q in questions):
        reasons.add(ReasonCode.UNVERIFIED_CONTEXT)
    if any(q.citation_violations for q in questions):
        reasons.add(ReasonCode.CITATION_VIOLATION)
    if (not identity.tracked_tree_clean or not identity.index_clean or identity.untracked_runtime_files):
        reasons.add(ReasonCode.UNCOMMITTED_RUNTIME_CODE)
    if identity.corpus_fingerprint_before != identity.corpus_fingerprint_after:
        reasons.add(ReasonCode.CORPUS_CHANGED)
    if not integrity.duplicate_call_audit_passed:
        reasons.add(ReasonCode.DUPLICATE_CALL)
    if integrity.early_stop:
        reasons.add(ReasonCode.EARLY_STOP)
    if not identity.classifier_metadata_complete:
        reasons.add(ReasonCode.CLASSIFIER_METADATA_MISSING)
    ordered = tuple(sorted(reasons, key=lambda r: r.value))
    if not reasons:
        return RunStatus.COMPLETE, ordered
    if reasons == {ReasonCode.UNVERIFIED_CONTEXT}:
        return RunStatus.COMPLETE_WITH_UNVERIFIED_CONTEXT, ordered
    return RunStatus.INCOMPLETE, ordered


@dataclass(frozen=True, slots=True)
class RagBaselineReport:
    report_format: str
    report_kind: str
    label: str
    identity: RagRunIdentity
    counters: CallCounters
    questions: tuple[QuestionRecord, ...]
    integrity: RunIntegrity
    metrics: tuple[MetricEntry, ...]
    descriptives: tuple[DescriptiveEntry, ...]
    evidence: EvidenceRef
    run_status: RunStatus
    reasons: tuple[ReasonCode, ...]
    is_v1_baseline: bool

    def __post_init__(self) -> None:
        _typecheck(self)
        _need(self.report_format == REPORT_FORMAT and self.report_kind == REPORT_KIND
              and self.label == REPORT_LABEL, "REPORT_HEADER", "report")
        ids = tuple(q.question_id for q in self.questions)
        _need(_unique(ids) and set(ids) <= set(self.identity.question_ids), "QUESTION_SET", "report.questions")
        _need(sum(q.section is Section.ANSWERABLE for q in self.questions) <= ANSWERABLE_COUNT
              and sum(q.section is Section.UNANSWERABLE for q in self.questions) <= UNANSWERABLE_COUNT,
              "SECTION_OVERFLOW", "report.questions")
        _need(self.counters == derive_counters(self.questions), "COUNTERS_MISMATCH", "report.counters")
        window = (_check_ts(self.identity.started_at, "identity.started_at"),
                  _check_ts(self.identity.finished_at, "identity.finished_at"))
        for question in self.questions:
            for a in question.attempts:
                stamps = [_check_ts(a.finished_at, "attempt.finished_at")]
                if a.llm_started_at is not None:
                    stamps.append(_check_ts(a.llm_started_at, "attempt.llm_started_at"))
                _need(all(window[0] <= t <= window[1] for t in stamps), "ATTEMPT_OUTSIDE_RUN", "report.questions")
        _need(_unique(tuple((m.name, m.section) for m in self.metrics))
              and _unique(tuple(d.name for d in self.descriptives)), "METRIC_DUPLICATE", "report.metrics")
        status, reasons = derive_run_status(self.identity, self.questions, self.integrity)
        _need(self.run_status is status and self.reasons == reasons, "RUN_STATUS_MISMATCH", "report.run_status")
        _need(self.is_v1_baseline is (status is RunStatus.COMPLETE), "BASELINE_FLAG", "report.is_v1_baseline")


def outcome_distribution(questions: tuple[QuestionRecord, ...]) -> dict[str, int]:
    return {c.value: sum(q.outcome_category is c for q in questions) for c in OutcomeCategory}


# ---------- serialization ----------

def to_document(obj: Any) -> Any:
    """Plain JSON-able structure of a report (enums by value, tuples as lists)."""
    if is_dataclass(obj) and not isinstance(obj, type):
        return {f.name: to_document(getattr(obj, f.name)) for f in fields(obj)}
    if isinstance(obj, Enum):
        return obj.value
    if isinstance(obj, tuple):
        return [to_document(v) for v in obj]
    return obj


def serialize_report(report: RagBaselineReport) -> bytes:
    """Canonical UTF-8 JSON: sorted keys, no whitespace, no NaN, a final newline (as ``report.serialize_report``)."""
    try:
        text = json.dumps(to_document(report), sort_keys=True, separators=(",", ":"), ensure_ascii=False,
                          allow_nan=False)
    except (TypeError, ValueError):
        raise _fail("REPORT_UNSERIALIZABLE", "report") from None
    return (text + "\n").encode("utf-8")


def report_sha256(report: RagBaselineReport) -> str:
    return hashlib.sha256(serialize_report(report)).hexdigest()


def _build(tp: Any, data: Any, path: str) -> Any:
    origin = typing.get_origin(tp)
    if origin is typing.Union or origin is getattr(types, "UnionType", object()):
        if data is None:
            return None
        args = [a for a in typing.get_args(tp) if a is not type(None)]
        return _build(args[0], data, path)
    if origin is tuple:
        if type(data) is not list:
            raise _fail("LOAD_TYPE", path)
        item = typing.get_args(tp)[0]
        return tuple(_build(item, v, f"{path}[{i}]") for i, v in enumerate(data))
    if isinstance(tp, type) and issubclass(tp, Enum):
        try:
            return tp(data)
        except ValueError:
            raise _fail("LOAD_ENUM", path) from None
    if isinstance(tp, type) and is_dataclass(tp):
        if type(data) is not dict:
            raise _fail("LOAD_TYPE", path)
        hints = typing.get_type_hints(tp, globalns=globals())
        names = {f.name for f in fields(tp)}
        if set(data) != names:
            raise _fail("LOAD_FIELDS", path)
        return tp(**{n: _build(hints[n], data[n], f"{path}.{n}") for n in names})
    if tp is float and type(data) is int:
        raise _fail("LOAD_TYPE", path)  # floats are written as floats; an int here is a different type
    return data


def load_report(data: bytes, *, expected_sha256: str | None = None) -> RagBaselineReport:
    """Parse and fully re-validate a serialized report. Unknown or missing fields, wrong types, a tampered
    status or a hash different from ``expected_sha256`` are refused."""
    if type(data) is not bytes:
        raise _fail("LOAD_TYPE", "report")
    if expected_sha256 is not None and hashlib.sha256(data).hexdigest() != expected_sha256:
        raise _fail("REPORT_HASH_MISMATCH", "report")
    try:
        document: Mapping[str, Any] = json.loads(data.decode("utf-8"))
    except (UnicodeDecodeError, ValueError):
        raise _fail("REPORT_UNPARSEABLE", "report") from None
    report = _build(RagBaselineReport, document, "report")
    if serialize_report(report) != data:
        raise _fail("REPORT_NOT_CANONICAL", "report")
    return report
