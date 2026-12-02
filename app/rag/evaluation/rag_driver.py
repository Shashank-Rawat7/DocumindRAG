"""C11.2: the offline run driver of the V1 RAG baseline run.

For each controlled question the driver registers a request in the scratch database, runs the unmodified
``run_chat_pipeline`` in-process with a ``CapturingProvider`` (``rag_capture``), and then builds one C11.1
``QuestionRecord`` from three independent sources that must agree:

    the journal         what the wrapper was invoked with and what the provider returned
    the database        the attempts, request, assistant message and citations the pipeline persisted
    the prompt rebuild  the prompt re-derived after the run (same embedder, same retrieval, same ``build_prompt``)

A rebuilt prompt is trusted only when its system and user messages equal the captured ones byte for byte
(capture status ``verified``); otherwise the record says ``unverified_*`` and carries no reconstructed source.
A question whose three sources cannot be reconciled is NOT turned into a record: it is reported in
``DriverRunResult.unreconciled`` and the run stops, so a broken harness never produces a plausible report row.

``interrupted`` is derived from journal evidence only: a ``question_interrupted`` marker (KeyboardInterrupt,
SystemExit, GeneratorExit) or a ``question_resumed`` marker that did not follow an ordinary ``question_error``. The driver has no way to set it to make validation pass.

The abstention proxy is not frozen, so the driver contains no matching logic: the caller supplies ``annotate``
(published answer, persisted citation count -> an annotation with the ``AbstentionAnnotation`` fields). The real
one is ``rag_abstention.annotate``. The hook receives nothing else: not the question, the gold label or the section.

Offline only: the scratch database must not be ``documind_db``, and no Groq client is created here.
"""
from __future__ import annotations

import json
import math
import time
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Any

from sqlalchemy import select
from sqlalchemy.orm import Session

from app.core.chat_config import ChatSettings
from app.models.chat_request import ChatRequest
from app.models.chat_request_attempt import ChatRequestAttempt
from app.models.message import Message
from app.models.message_citation import MessageCitation
from app.rag import chat_pipeline as pipeline_module
from app.rag.chat_citations import resolve_citations
from app.rag.chat_idempotency import canonical_request_sha256
from app.rag.chat_prompt import build_prompt
from app.rag.chat_provider import ChatProvider
from app.rag.chat_request_registration import RegistrationOutcome, register_request
from app.rag.embedder import Embedder
from app.rag.evaluation.rag_capture import (
    PROVIDER_CALL_CAP,
    CapturingProvider,
    EvidenceFiles,
    ExecutionGate,
    JournalWriter,
    QuestionState,
    sha256_text,
)
from app.rag.evaluation.rag_report import (
    SCRATCH_FORBIDDEN_DB,
    TOP_K,
    AbstentionClass,
    AttemptRecord,
    AttemptStatus,
    CaptureRecord,
    CaptureStatus,
    CitationRecord,
    ContextSource,
    PipelineOutcome,
    ProviderCallRecord,
    QuestionRecord,
    RefusalReason,
    RefusedInvocation,
    ResultKind,
    ScriptProfile,
    Section,
    derive_ledger_status,
    derive_outcome_category,
)
from app.rag.evaluation.rag_run_controls import (
    STOP_CIRCUIT_BREAKER,
    STOP_IDENTITY,
    RunTokenBudget,
    breaker_tripped,
    compute_budget_state,
    consecutive_final_failures,
)
from app.rag.evaluation.rag_run_controls import early_stop as stop_is_early
from app.rag.evaluation.schema import EvaluationDataError
from app.rag.retrieval import retrieve_chunks

FINGERPRINT_OPERATION = "chat.ask"  # app.api.chat.FINGERPRINT_OPERATION: the same request fingerprint as the API


class DriverError(Exception):
    """The driver refused to run or to continue. Messages never contain questions, prompts or answers."""


class ReconciliationError(Exception):
    """The journal, the database and the rebuild of one question cannot be reconciled."""

    def __init__(self, code: str) -> None:
        super().__init__(code)
        self.code = code


@dataclass(frozen=True, slots=True)
class EvalQuestion:
    question_id: str
    section: Section
    question: str
    query_language: str


@dataclass(frozen=True, slots=True)
class AbstentionAnnotation:
    abstention_class: AbstentionClass
    weak_match_only: bool
    pattern_ids: tuple[str, ...]
    script_profile: ScriptProfile


Annotator = Callable[[str, int], AbstentionAnnotation]  # (published answer, number of persisted citations)


@dataclass(frozen=True, slots=True)
class DriverRunResult:
    run_id: str
    questions: tuple[QuestionRecord, ...]
    unreconciled: dict[str, str] = field(default_factory=dict)  # question_id -> reconciliation code
    not_run: tuple[str, ...] = ()
    # completed | capacity | budget | circuit_breaker | identity_unverified | operator_stop | harness_anomaly
    # | unreconciled
    stop_reason: str = "completed"
    calls_started: int = 0
    refused_invocations: int = 0
    tokens_spent: int = 0  # settled + reserved, from the journal (see rag_run_controls)
    consecutive_final_failures: int = 0

    @property
    def early_stop(self) -> bool:
        """The ``RunIntegrity.early_stop`` value: the run ended for any reason other than completing every question."""
        return stop_is_early(self.stop_reason, len(self.not_run))


def _second(moment: datetime) -> str:
    return moment.strftime("%Y-%m-%dT%H:%M:%SZ")


def input_identity(item: EvalQuestion) -> str:
    """SHA-256 of everything about a question that the record depends on: id, exact text, section, language."""
    payload = {"question_id": item.question_id, "question": item.question, "section": item.section.value,
               "query_language": item.query_language}
    return sha256_text(json.dumps(payload, sort_keys=True, separators=(",", ":"), ensure_ascii=False))


def idempotency_key(run_id: str, question_id: str) -> str:
    return f"c11.{run_id}.{question_id}"  # inside the API key alphabet; question ids are already restricted


class RunDriver:
    def __init__(self, *, session_factory: Callable[[], Session], owner_id: int, inner_provider: ChatProvider,
                 embedder: Embedder, settings: ChatSettings, evidence_dir: Path, run_id: str,
                 corpus_keys: Mapping[int, str], annotate: Annotator,
                 sleep: Callable[[float], None] = time.sleep, call_cap: int = PROVIDER_CALL_CAP,
                 clock: Callable[[], float] = time.perf_counter,
                 pipeline_runner: Callable[..., Any] = pipeline_module.run_chat_pipeline,
                 pacing_seconds: float = 0.0, circuit_breaker_threshold: int | None = None,
                 token_budget: int | None = None, execution_gate: ExecutionGate | None = None,
                 min_call_interval_seconds: float = 0.0) -> None:
        # The controls default to off here; ``rag_run_prep.build_run_driver`` sets the approved C11 values.
        if (isinstance(pacing_seconds, bool) or not isinstance(pacing_seconds, (int, float)) or pacing_seconds < 0
                or math.isnan(pacing_seconds)):
            raise ValueError("pacing_seconds must be a number >= 0")
        if (isinstance(min_call_interval_seconds, bool) or not isinstance(min_call_interval_seconds, (int, float))
                or not math.isfinite(min_call_interval_seconds) or min_call_interval_seconds < 0):
            raise ValueError("min_call_interval_seconds must be a finite number >= 0")
        if circuit_breaker_threshold is not None and (
                type(circuit_breaker_threshold) is not int or circuit_breaker_threshold < 1):
            raise ValueError("circuit_breaker_threshold must be None or an int >= 1")
        self._pacing_seconds = float(pacing_seconds)
        self._breaker_threshold = circuit_breaker_threshold
        self._execution_gate = execution_gate
        self._pipeline = pipeline_runner
        self._session_factory = session_factory
        self._owner_id = owner_id
        self._embedder = embedder
        self._settings = settings
        self._run_id = run_id
        self._corpus_keys = dict(corpus_keys)
        self._annotate = annotate
        self._sleep = sleep
        self._clock = clock
        self.evidence = EvidenceFiles(evidence_dir)
        self.journal = JournalWriter(self.evidence.journal_path, run_id)
        self.provider = CapturingProvider(inner_provider, self.journal, self.evidence, call_cap=call_cap,
                                          budget_gate=None if token_budget is None else RunTokenBudget(token_budget),
                                          execution_gate=execution_gate,
                                          min_call_interval_seconds=min_call_interval_seconds, sleep=sleep)
        self._guard_database()

    def close(self) -> None:
        self.journal.close()

    # ---------- guards ----------

    def _guard_database(self) -> None:
        with self._session_factory() as db:
            name = db.get_bind().url.database
        if not name or name == SCRATCH_FORBIDDEN_DB:
            raise DriverError("the run must use an isolated scratch database, never the application database")

    # ---------- the run ----------

    def run(self, questions: Sequence[EvalQuestion], *, should_stop: Callable[[], bool] | None = None,
            stop_on_anomaly: bool = True) -> DriverRunResult:
        ids = [q.question_id for q in questions]
        if len(set(ids)) != len(ids):
            raise DriverError("duplicate question ids")
        for item in questions:  # before anything is written: a recorded question must return with the same input
            recorded = self.journal.state.questions.get(item.question_id)
            if recorded is not None and recorded.started and recorded.input_sha256 != input_identity(item):
                raise DriverError("a question differs from the input recorded in the journal")
        missing = set(self.journal.state.questions) - set(ids)
        if any(self.journal.state.questions[name].started for name in missing):
            raise DriverError("the journal records a question that is not in the input")  # e.g. an id was changed
        self.journal.append("run_resumed" if self.journal.state.events else "run_started", question_count=len(ids))
        records: list[QuestionRecord] = []
        unreconciled: dict[str, str] = {}
        stop_reason = "completed"
        position = 0
        executed = 0  # questions executed by this process: pacing separates them, and never precedes the first
        for position, item in enumerate(questions):
            state = self.journal.state.question(item.question_id)
            if not state.finished:
                if should_stop is not None and should_stop():
                    stop_reason = "operator_stop"
                    break
                if breaker_tripped(self.journal.state, self._breaker_threshold):  # the streak comes from the journal
                    stop_reason = STOP_CIRCUIT_BREAKER
                    break
                refusal = self.provider.admission_refusal(item.question_id)  # "capacity" | "budget" | None
                if refusal is not None:
                    stop_reason = refusal
                    break
                if self._execution_gate is not None:  # before every question this process executes (also on resume)
                    try:
                        self._execution_gate.verify()
                    except Exception:  # noqa: BLE001 - any failure to verify refuses execution; nothing is exposed
                        stop_reason = STOP_IDENTITY
                        break
                if executed and self._pacing_seconds > 0:
                    self._sleep(self._pacing_seconds)  # not a retry sleep: it is never journaled as one
                self._execute(item, state)
                executed += 1
            try:
                record = self._build_record(item)
            except (ReconciliationError, EvaluationDataError) as exc:
                unreconciled[item.question_id] = (
                    exc.code if isinstance(exc, ReconciliationError) else "schema_" + exc.issues[0].code.lower())
                stop_reason = "unreconciled"
                position += 1
                break
            records.append(record)
            if stop_on_anomaly and (record.harness_refusal or record.outcome_category.value == "o5_anomaly"
                                    or record.ledger_status.value == "mismatch"):
                stop_reason = "harness_anomaly"
                position += 1
                break
        else:
            position = len(questions)
        not_run = tuple(q.question_id for q in questions[position:])
        if stop_reason == "completed" and not_run:  # pragma: no cover - the loop only ends early with a reason
            stop_reason = "operator_stop"
        spent = compute_budget_state(self.journal.state).spent
        streak = consecutive_final_failures(self.journal.state)
        self.journal.append("run_stopped", reason=stop_reason, not_run=len(not_run), tokens_spent=spent,
                            consecutive_final_failures=streak)
        return DriverRunResult(self._run_id, tuple(records), unreconciled, not_run, stop_reason,
                               self.journal.state.calls_started, self.journal.state.refused, spent, streak)

    # ---------- one question ----------

    def _execute(self, item: EvalQuestion, state: QuestionState) -> None:
        key = idempotency_key(self._run_id, item.question_id)
        fingerprint = canonical_request_sha256(FINGERPRINT_OPERATION, None, item.question, {})
        with self._session_factory() as db:
            registered = register_request(db, self._owner_id, key, fingerprint, conversation_id=None)
        if state.started:
            # A resume must find the very request the journal recorded. A request that already completed (the
            # process died after the database commit and before ``question_finished``) is not an error: the
            # pipeline answers it as a replay without any provider call, and the record says so (O5, interrupted).
            replay = registered.outcome in (RegistrationOutcome.IN_PROGRESS_REPLAY,
                                            RegistrationOutcome.SUCCEEDED_REPLAY,
                                            RegistrationOutcome.FAILED_REPLAY)
            if not replay or registered.request_id != state.request_id or key != state.idempotency_key:
                raise DriverError("the database does not hold the request that the journal recorded")
            self.journal.append("question_resumed", question_id=item.question_id)
        else:
            if registered.outcome is not RegistrationOutcome.CREATED:
                raise DriverError("the request key is already used by a request this journal never recorded")
            self.journal.append("question_started", question_id=item.question_id,
                                request_id=registered.request_id, idempotency_key=key,
                                input_sha256=input_identity(item))
        slept = [self.journal.state.question(item.question_id).retry_sleep_ms]  # cumulative across executions

        def recording_sleep(seconds: float) -> None:
            slept[0] += max(0, round(seconds * 1000))
            self.journal.append("retry_sleep", question_id=item.question_id, ms=slept[0])
            self._sleep(seconds)

        self.provider.begin_question(item.question_id)
        started = self._clock()
        try:
            with self._session_factory() as db:
                result = self._pipeline(
                    db, owner_id=self._owner_id, request_id=registered.request_id, question=item.question,
                    provider=self.provider, settings=self._settings, embedder=self._embedder,
                    sleep=recording_sleep)
        except (KeyboardInterrupt, SystemExit, GeneratorExit) as exc:
            # a genuine interruption of the process: the only exceptions that count as interruption evidence
            self.journal.append("question_interrupted", question_id=item.question_id,
                                error_class=type(exc).__name__)
            raise
        except BaseException as exc:
            # an ordinary failure of the harness or infrastructure: recorded, but never interruption evidence
            self.journal.append("question_error", question_id=item.question_id, error_class=type(exc).__name__)
            raise
        finally:
            self.provider.end_question()
        wall_ms = max(0, round((self._clock() - started) * 1000))
        self.journal.append(
            "question_finished", question_id=item.question_id, retry_sleep_ms=slept[0],
            outcome={"pipeline_outcome": result.outcome.value, "error_code": result.error_code,
                     "failure_kind": None if result.failure_kind is None else result.failure_kind.value,
                     "wall_ms": wall_ms, "request_id": registered.request_id})

    # ---------- building the record ----------

    def _build_record(self, item: EvalQuestion) -> QuestionRecord:
        state = self.journal.state.question(item.question_id)
        if not state.finished or state.outcome is None or state.request_id is None:
            raise ReconciliationError("question_not_finished")
        if state.dangling:
            raise ReconciliationError("call_not_finished")  # a crash inside a call cannot be represented
        with self._session_factory() as db, db.begin():
            request = db.execute(select(ChatRequest).where(
                ChatRequest.id == state.request_id, ChatRequest.owner_id == self._owner_id)).scalar_one_or_none()
            if request is None or request.idempotency_key != state.idempotency_key:
                raise ReconciliationError("request_missing")
            _reconcile_request_state(request, state.outcome or {})
            rows = db.execute(select(ChatRequestAttempt).where(ChatRequestAttempt.request_id == request.id)
                              .order_by(ChatRequestAttempt.attempt_number)).scalars().all()
            if any(row.purpose != "generation" for row in rows):
                # provider invocations are matched to started attempts by position: another purpose shifts the match
                raise ReconciliationError("non_generation_attempt")
            message = citations = None
            if request.assistant_message_id is not None:
                message = db.execute(select(Message.content).where(
                    Message.id == request.assistant_message_id)).scalar_one_or_none()
                citations = db.execute(select(MessageCitation).where(
                    MessageCitation.message_id == request.assistant_message_id)
                    .order_by(MessageCitation.ordinal)).scalars().all()
            db_attempts = [_attempt_values(a) for a in rows]
            db_citations = [_citation_values(c) for c in (citations or [])]
        try:
            attempts = tuple(AttemptRecord(**values) for values in db_attempts)
        except (ValueError, TypeError, KeyError) as exc:
            raise ReconciliationError("attempt_unreadable") from exc
        return self._assemble(item, state, attempts, message, tuple(db_citations))

    def _assemble(self, item: EvalQuestion, state: QuestionState, attempts: tuple[AttemptRecord, ...],
                  published_text: str | None, db_citations: tuple[dict[str, object], ...]) -> QuestionRecord:
        outcome = state.outcome or {}
        started = [a for a in attempts if a.llm_started_at is not None]
        invocations = [state.invocations[i] for i in sorted(state.invocations)]
        if len(invocations) > len(started):
            raise ReconciliationError("invocation_without_attempt")
        calls: list[ProviderCallRecord] = []
        refusals: list[RefusedInvocation] = []
        for position, inv in enumerate(invocations):
            number = started[position].attempt_number
            if inv.kind == "refusal":
                refusals.append(RefusedInvocation(inv.index, number, RefusalReason(inv.refusal_reason)))
            elif inv.kind == "call" and inv.finished and inv.call_index is not None:
                calls.append(ProviderCallRecord(
                    call_index=inv.call_index, invocation_index=inv.index, attempt_number=number,
                    result_kind=ResultKind(inv.result_kind), error_code=inv.error_code,
                    prompt_tokens=inv.prompt_tokens, completion_tokens=inv.completion_tokens,
                    generate_ms=inv.generate_ms or 0, system_sha256=inv.system_sha256 or "",
                    user_sha256=inv.user_sha256 or "", retry_after_ms=inv.retry_after_ms,
                    raised_class=inv.raised_class))
            else:
                raise ReconciliationError("invocation_undecided")
        pipeline_outcome = PipelineOutcome(outcome["pipeline_outcome"])
        final_status = attempts[-1].status if attempts else None
        harness_refusal = bool(refusals)
        category = derive_outcome_category(pipeline_outcome, final_status, harness_refusal)
        published = category.value == "o1_published"
        interrupted = state.interruptions > 0
        ledger, extra = derive_ledger_status(len(started), len(calls), len(refusals), interrupted)

        capture, rebuilt_sources = self._capture(item, state, calls)
        raw_hash = raw_chars = None
        raw_texts = self.evidence.read_raw_answers(item.question_id)
        for call in calls:  # every completed call must have its raw answer on disk, matching the journal
            if call.result_kind is ResultKind.COMPLETED:
                inv = state.invocations[call.invocation_index]
                text = raw_texts.get(call.invocation_index)
                if text is None or sha256_text(text) != inv.raw_answer_sha256 or len(text) != inv.raw_answer_chars:
                    raise ReconciliationError("raw_answer_missing")
        last = calls[-1] if calls and calls[-1].result_kind is ResultKind.COMPLETED else None
        raw_text: str | None = None
        if last is not None:
            raw_text = raw_texts[last.invocation_index]
            inv = state.invocations[last.invocation_index]
            raw_hash, raw_chars = inv.raw_answer_sha256, inv.raw_answer_chars
        pub_hash = pub_chars = None
        invalid = 0
        citations: tuple[CitationRecord, ...] = ()
        annotation = None
        if published:
            if published_text is None:
                raise ReconciliationError("published_answer_missing")
            pub_hash, pub_chars = sha256_text(published_text), len(published_text)
            citations = tuple(CitationRecord(**values) for values in db_citations)  # type: ignore[arg-type]
            annotation = self._annotate(published_text, len(citations))  # the persisted message_citations rows
            if capture.status is CaptureStatus.VERIFIED and raw_text is not None and rebuilt_sources is not None:
                invalid = resolve_citations(raw_text, rebuilt_sources).invalid_marker_count
        return QuestionRecord(
            question_id=item.question_id, section=item.section, query_language=item.query_language,
            retrieval_type="A", chat_request_id=str(state.request_id), idempotency_key=state.idempotency_key or "",
            pipeline_outcome=pipeline_outcome, outcome_category=category, error_code=outcome.get("error_code"),
            failure_kind=outcome.get("failure_kind"), final_attempt_status=final_status, attempts=attempts,
            provider_calls=tuple(calls), refused_invocations=tuple(refusals), capture=capture,
            pipeline_wall_ms=int(outcome.get("wall_ms", 0)), retry_sleep_ms=state.retry_sleep_ms,
            raw_answer_sha256=raw_hash, raw_answer_chars=raw_chars, published_answer_sha256=pub_hash,
            published_answer_chars=pub_chars, invalid_marker_count=invalid, citations=citations,
            abstention_class=None if annotation is None else annotation.abstention_class,
            weak_match_only=False if annotation is None else annotation.weak_match_only,
            abstention_pattern_ids=() if annotation is None else tuple(annotation.pattern_ids),
            answer_script_profile=ScriptProfile.NONE if annotation is None else annotation.script_profile,
            ledger_status=ledger, harness_refusal=harness_refusal, db_started_attempts=len(started),
            started_without_invocation=extra, interrupted=interrupted)

    # ---------- the prompt rebuild ----------

    def _capture(self, item: EvalQuestion, state: QuestionState, calls: list[ProviderCallRecord]):
        """(CaptureRecord, rebuilt PromptSource tuple or None). Trust a rebuild only on byte equality."""
        lost = CaptureRecord(CaptureStatus.UNVERIFIED_LOST, None, False, (), (), None)
        if not calls:
            return CaptureRecord(CaptureStatus.NO_CONTEXT_SUPPLIED, None, False, (), (), None), None
        prompts = self.evidence.read_prompts(item.question_id)  # an unreadable file is an integrity failure
        for call in calls:  # every invocation, retries included, needs its own matching prompt record
            seen = prompts.get(call.invocation_index)
            if (seen is None or sha256_text(seen[0]) != call.system_sha256
                    or sha256_text(seen[1]) != call.user_sha256):
                return lost, None
        try:
            vector = self._embedder.embed_query(item.question)
            with self._session_factory() as db, db.begin():
                chunks = retrieve_chunks(db, owner_id=self._owner_id, query_vector=vector,
                                         embedding_id=self._embedder.embedding_id, top_k=TOP_K)
            rebuilt = build_prompt(item.question, chunks)
        except Exception:  # noqa: BLE001 - an unusable rebuild is "lost", never a crash and never a leak
            return lost, None
        rebuilt_pair = (rebuilt.system_message, rebuilt.user_message)
        # the rebuild must equal EVERY invocation's captured prompt, byte for byte; the first is not trusted alone
        if any(prompts[call.invocation_index] != rebuilt_pair for call in calls):
            return CaptureRecord(CaptureStatus.UNVERIFIED_MISMATCH, False, False, (), (), None), None
        try:
            sources = tuple(ContextSource(
                marker=s.marker, chunk_id=s.chunk.chunk_id, document_id=s.chunk.document_id,
                corpus_key=self._corpus_keys[s.chunk.document_id], chunk_index=s.chunk.chunk_index,
                start_offset=s.chunk.start_offset, end_offset=s.chunk.end_offset, page_start=s.chunk.page_start,
                page_end=s.chunk.page_end, source_version=s.chunk.source_version,
                source_sha256=s.chunk.source_sha256, chunk_text_sha256=sha256_text(s.chunk.text),
                span_sha256=s.chunk.span_sha256) for s in rebuilt.sources)
        except KeyError:
            return lost, None  # a source document with no known corpus key cannot be identified
        texts = [s.chunk.text for s in rebuilt.sources]
        ambiguous = len(set(texts)) != len(texts)  # identical rendered text: the prompt cannot tell the chunks apart
        status = CaptureStatus.UNVERIFIED_AMBIGUOUS if ambiguous else CaptureStatus.VERIFIED
        return (CaptureRecord(status, True, ambiguous, sources, tuple(rebuilt.dropped_chunk_ids),
                              rebuilt.estimated_prompt_tokens), rebuilt.sources)


_SUCCESS_OUTCOMES = frozenset({"answered", "replayed_success"})
_FAILURE_OUTCOMES = frozenset({"failed", "replayed_failure"})


def _reconcile_request_state(request: ChatRequest, outcome: dict[str, Any]) -> None:
    """The persisted request must say what the journal says the pipeline returned."""
    name = outcome.get("pipeline_outcome")
    if outcome.get("request_id") != request.id:
        raise ReconciliationError("request_state_mismatch")
    if name in _SUCCESS_OUTCOMES:
        ok = (request.status == "succeeded" and request.error_code is None
              and request.assistant_message_id is not None)
    elif name in _FAILURE_OUTCOMES:
        ok = (request.status == "failed" and request.error_code is not None
              and request.error_code == outcome.get("error_code") and request.assistant_message_id is None)
    else:  # nothing was settled by this call
        ok = request.status == "in_progress"
    if not ok:
        raise ReconciliationError("request_state_mismatch")


def _attempt_values(row: ChatRequestAttempt) -> dict[str, object]:
    if row.finished_at is None:
        raise ReconciliationError("attempt_still_running")
    return {
        "attempt_number": row.attempt_number, "status": AttemptStatus(row.status),
        "reserved_tokens": row.reserved_tokens, "prompt_tokens": row.prompt_tokens,
        "completion_tokens": row.completion_tokens, "charged_tokens": row.charged_tokens,
        "error_code": row.error_code,
        "llm_started_at": None if row.llm_started_at is None else _second(row.llm_started_at),
        "finished_at": _second(row.finished_at)}


def _citation_values(row: MessageCitation) -> dict[str, object]:
    return {
        "ordinal": row.ordinal, "marker": row.marker, "chunk_id": row.chunk_id, "document_id": row.document_id,
        "chunk_index": row.chunk_index, "start_offset": row.start_offset, "end_offset": row.end_offset,
        "page_start": row.page_start, "page_end": row.page_end, "span_sha256": row.span_sha256,
        "source_version": row.source_version, "source_sha256": row.source_sha256}
