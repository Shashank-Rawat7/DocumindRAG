"""C11.2: the append-only evidence journal and the provider capture wrapper of the V1 RAG baseline run.

Nothing here knows the database, the pipeline or the report schema. ``CapturingProvider`` wraps any
``ChatProvider``; the pipeline calls it exactly as it would call the real provider. For every wrapper
invocation it records, in an fsynced JSONL journal:

    invocation -> call_refused                    (the cap or the per-question limit was hit; nothing was called)
    invocation -> call_started -> call_finished   (one real ``generate()`` of the underlying provider)

The refusal conditions are decided first. Only a call that will be made waits for the minimum call interval and then
passes the execution gate a second time, and only after that are ``invocation`` and ``call_started`` written. A refusal
by that second check therefore raises ``ExecutionRefused`` with nothing journaled (no dangling invocation, no call
counted, no budget charged), exactly like the first check.

Lease note: the wait happens inside the attempt's 60 s lease (taken by ``start_attempt`` just before the call). The
provider's configured timeout phases add up to 38 s (connect 3, write 3, pool 2, read 30), which is NOT a strict
wall-clock bound: the read timeout measures inactivity between chunks. With the 14 s interval the nominal time left
under the lease is therefore 60 - 14 - 38 = 8 s. A slow or trickling response can exceed that and end in
``LEASE_EXPIRED`` (the pipeline then stops that question and never regenerates). This is a known limit, not a bound.

``call_started`` is written (and fsynced) BEFORE the underlying call, so a crash during a call leaves a
dangling ``call_started`` as evidence. The exact system and user messages go to ``prompts.jsonl`` and the raw
provider answer to ``raw_answers.jsonl``; the journal itself carries only hashes, counts and timings. All three
files live in an evidence directory that must be outside any Git working tree.

A refused invocation returns the provider's own ``REJECTED`` / ``provider_rejected`` result, which the pipeline
settles through ``reject_and_fail_request`` (atomic, charge 0). It never raises: an exception would be settled
as UNCERTAIN and charge the reservation.
"""
from __future__ import annotations

import hashlib
import json
import math
import os
import time
from collections.abc import Callable
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Protocol

from app.rag import chat_error_codes as codes
from app.rag.chat_provider import (
    ChatProvider,
    ProviderResult,
    ProviderResultKind,
    rejected,
)

PROVIDER_CALL_CAP = 48
MAX_CALLS_PER_QUESTION = 2
JOURNAL_NAME = "journal.jsonl"
PROMPTS_NAME = "prompts.jsonl"
RAW_ANSWERS_NAME = "raw_answers.jsonl"

EVENTS = frozenset({
    "run_started", "run_resumed", "run_stopped", "question_started", "question_resumed", "question_finished",
    "question_interrupted", "question_error", "invocation", "call_refused", "call_started", "call_finished", "retry_sleep",
})


class EvidenceError(Exception):
    """The evidence directory or a journal is unusable. Messages never contain prompts or answers."""


def sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def utc_iso(moment: datetime) -> str:
    return moment.astimezone(timezone.utc).strftime("%Y-%m-%dT%H:%M:%S.%fZ")  # noqa: UP017 - Python 3.10


def _canonical(obj: dict[str, Any]) -> str:
    return json.dumps(obj, sort_keys=True, separators=(",", ":"), ensure_ascii=False, allow_nan=False)


@dataclass(frozen=True)
class PathOps:
    """The path functions of one platform. ``HOST_PATHS`` is the running platform; a test passes the ``ntpath``
    functions with a fake ``realpath`` to exercise the Windows rules (links, 8.3 names, ``subst`` drives) offline."""

    isabs: Callable[[str], bool]
    realpath: Callable[[str], str]
    abspath: Callable[[str], str]
    normcase: Callable[[str], str]
    commonpath: Callable[[list[str]], str]


HOST_PATHS = PathOps(lambda text: Path(text).is_absolute(), os.path.realpath, os.path.abspath, os.path.normcase,
                     os.path.commonpath)


def resolved_inside(path: str | Path, root: str | Path, ops: PathOps = HOST_PATHS) -> bool:
    """``path`` is ``root`` or below it once both are fully resolved (links, junctions, ``..``; case on Windows)."""
    try:
        resolved_root = ops.normcase(ops.realpath(str(root)))
        return ops.commonpath([ops.normcase(ops.realpath(str(path))), resolved_root]) == resolved_root
    except (ValueError, OSError):
        return False  # different drives, or a path that cannot be resolved: not provably inside


def same_resolved_file(first: str | Path, second: str | Path, ops: PathOps = HOST_PATHS) -> bool:
    try:
        return ops.normcase(ops.realpath(str(first))) == ops.normcase(ops.realpath(str(second)))
    except (ValueError, OSError):
        return False


def clean_absolute(path: object, ops: PathOps = HOST_PATHS) -> Path | None:
    """``path`` as a ``Path`` if it is absolute and resolving it changes nothing but case: no link, junction, 8.3 short
    name, ``subst`` or mapped drive, or extended-length prefix anywhere in it (``..`` is collapsed lexically first, as
    Win32 does). Anything else is ``None``: refused, never repaired, so the caller must supply the canonical path."""
    if not isinstance(path, (str, Path)):
        return None
    text = str(path)
    try:
        if not ops.isabs(text):
            return None
        same = ops.normcase(ops.realpath(text)) == ops.normcase(ops.abspath(text))
    except (ValueError, OSError):
        return None
    return Path(text) if same else None


def ensure_outside_git(path: Path) -> Path:
    """Evidence and raw answers stay out of Git: refuse any directory inside a Git working tree."""
    resolved = Path(path).resolve()
    for candidate in (resolved, *resolved.parents):
        if (candidate / ".git").exists():
            raise EvidenceError("the evidence directory must be outside any Git working tree")
    return resolved


# ---------- journal state (the same reducer replays a file and follows a live run) ----------

@dataclass
class InvocationState:
    index: int
    kind: str | None = None  # "call" | "refusal" | None (an invocation that never reached a decision)
    call_index: int | None = None
    refusal_reason: str | None = None
    system_sha256: str | None = None
    user_sha256: str | None = None
    finished: bool = False
    result_kind: str | None = None
    error_code: str | None = None
    prompt_tokens: int | None = None
    completion_tokens: int | None = None
    generate_ms: int | None = None
    retry_after_ms: int | None = None
    raised_class: str | None = None
    raw_answer_sha256: str | None = None
    raw_answer_chars: int | None = None
    reserved_tokens: int | None = None  # the quota reservation of the call (None: the run had no budget gate)


@dataclass
class QuestionState:
    question_id: str
    request_id: int | None = None
    idempotency_key: str | None = None
    input_sha256: str | None = None
    started: bool = False
    finished: bool = False
    finished_at_seq: int | None = None  # journal position of question_finished (orders the failure streak)
    interruptions: int = 0  # genuine process-death evidence only (see JournalState.apply)
    errors: int = 0  # ordinary execution failures that escaped the pipeline: NOT interruption evidence
    error_pending: bool = False
    outcome: dict[str, Any] | None = None
    retry_sleep_ms: int = 0  # cumulative over every execution of the question
    pending: int | None = None  # an invocation that has been journaled but not yet decided/finished
    invocations: dict[int, InvocationState] = field(default_factory=dict)
    abandoned: set[int] = field(default_factory=set)

    @property
    def calls_started(self) -> int:
        return sum(1 for i in self.invocations.values() if i.kind == "call")

    @property
    def refusals(self) -> int:
        return sum(1 for i in self.invocations.values() if i.kind == "refusal")

    @property
    def dangling(self) -> bool:
        """Evidence of a crash: a call that never finished, or an invocation that never reached a decision."""
        return any((i.kind == "call" and not i.finished) or i.kind is None for i in self.invocations.values())


_RESULT_KINDS = frozenset({"completed", "unusable", "rate_limited", "rejected", "uncertain", "raised"})
_REFUSAL_REASONS = frozenset({"run_cap", "question_limit", "run_budget"})


def _require(condition: bool) -> None:
    if not condition:
        raise EvidenceError("the journal is malformed")  # fixed text: a journal line may hold anything


def _is_hex64(value: Any) -> bool:
    return type(value) is str and len(value) == 64 and all(c in "0123456789abcdef" for c in value)


@dataclass
class JournalState:
    """Replays the journal and REJECTS any history the wrapper and driver cannot have written: wrong run, a gap
    or repeat in the sequence numbers, an event out of order, a duplicate invocation."""

    run_id: str | None = None
    questions: dict[str, QuestionState] = field(default_factory=dict)
    calls_started: int = 0
    refused: int = 0
    stop_reason: str | None = None
    stopped: bool = False  # between run_stopped and the run_resumed that must follow it
    events: int = 0

    def question(self, question_id: str) -> QuestionState:
        return self.questions.setdefault(question_id, QuestionState(question_id))

    def apply(self, event: dict[str, Any]) -> None:
        name = event.get("event")
        _require(name in EVENTS and event.get("seq") == self.events + 1)
        run_id = event.get("run_id")
        _require(type(run_id) is str and (self.run_id is None or run_id == self.run_id))
        if name == "run_started":
            _require(self.events == 0)
        else:
            _require(self.events > 0)
        if name == "run_stopped":
            _require(not self.stopped and all(q.pending is None for q in self.questions.values()))
            self.stop_reason, self.stopped = event.get("reason"), True
        elif name == "run_resumed":  # also legitimate with no run_stopped before it: the earlier process died
            self.stopped = False
        elif name == "run_started":
            pass
        else:
            _require(not self.stopped)  # a stopped run accepts nothing until it is explicitly resumed
            self._apply_question(name, event)
        self.run_id = run_id
        self.events += 1

    def _apply_question(self, name: str, event: dict[str, Any]) -> None:
        question_id = event.get("question_id")
        _require(type(question_id) is str and bool(question_id))
        q = self.questions.get(question_id)
        if name == "question_started":
            _require(q is None or not q.started)
            q = self.question(question_id)
            q.started, q.request_id, q.idempotency_key = True, event.get("request_id"), event.get("idempotency_key")
            q.input_sha256 = event.get("input_sha256")
            _require(type(q.request_id) is int and type(q.idempotency_key) is str and _is_hex64(q.input_sha256))
            return
        _require(q is not None and q.started and not q.finished)
        if name == "question_resumed":
            # a restart is process-death evidence, unless the previous execution ended in an ordinary error
            if not q.error_pending:
                q.interruptions += 1
            q.error_pending = False
            if q.pending is not None:  # the crash left an invocation undecided: keep it as dangling evidence
                q.abandoned.add(q.pending)
                q.pending = None
        elif name == "question_interrupted":
            q.interruptions += 1
        elif name == "question_error":
            q.errors += 1
            q.error_pending = True
        elif name == "retry_sleep":
            ms = event.get("ms")
            _require(type(ms) is int and ms >= q.retry_sleep_ms)
            q.retry_sleep_ms = ms
        elif name == "question_finished":
            outcome = event.get("outcome")
            _require(q.pending is None and type(outcome) is dict and type(outcome.get("pipeline_outcome")) is str
                     and event.get("retry_sleep_ms") == q.retry_sleep_ms)
            q.finished, q.outcome = True, outcome
            q.finished_at_seq = event["seq"]
        else:
            self._apply_invocation(name, event, q)

    def _apply_invocation(self, name: str, event: dict[str, Any], q: QuestionState) -> None:
        index = event.get("invocation_index")
        _require(type(index) is int)
        if name == "invocation":
            _require(q.pending is None and index == len(q.invocations) + 1)
            q.invocations[index] = InvocationState(index)
            q.pending = index
            return
        inv = q.invocations.get(index)
        _require(inv is not None and index not in q.abandoned)
        if name == "call_refused":
            _require(q.pending == index and inv.kind is None and event.get("reason") in _REFUSAL_REASONS)
            inv.kind, inv.refusal_reason = "refusal", event["reason"]
            q.pending = None
            self.refused += 1
        elif name == "call_started":
            _require(q.pending == index and inv.kind is None and event.get("call_index") == q.calls_started + 1
                     and q.calls_started < MAX_CALLS_PER_QUESTION
                     and _is_hex64(event.get("system_sha256")) and _is_hex64(event.get("user_sha256")))
            reserved = event.get("reserved_tokens")
            _require(reserved is None or (type(reserved) is int and reserved >= 0))
            inv.reserved_tokens = reserved
            inv.kind, inv.call_index = "call", event["call_index"]
            inv.system_sha256, inv.user_sha256 = event["system_sha256"], event["user_sha256"]
            self.calls_started += 1
        else:  # call_finished
            _require(q.pending == index and inv.kind == "call" and not inv.finished
                     and event.get("result_kind") in _RESULT_KINDS)
            inv.finished = True
            q.pending = None
            for key in ("result_kind", "error_code", "prompt_tokens", "completion_tokens", "generate_ms",
                        "retry_after_ms", "raised_class", "raw_answer_sha256", "raw_answer_chars"):
                setattr(inv, key, event.get(key))


def read_journal(path: Path) -> tuple[list[dict[str, Any]], bool]:
    """(events, truncated_tail). A torn final line (a crash mid-write) is reported and ignored; a bad line
    anywhere else is refused."""
    if not path.exists():
        return [], False
    data = path.read_bytes()
    events: list[dict[str, Any]] = []
    lines = data.split(b"\n")
    torn = False
    for position, raw in enumerate(lines):
        if raw == b"":
            if position == len(lines) - 1:  # the empty segment after the final newline: the normal end of a file
                continue
            raise EvidenceError("the journal holds a blank line")
        try:
            event = json.loads(raw.decode("utf-8"))
            if type(event) is not dict or event.get("event") not in EVENTS:
                raise ValueError
        except ValueError:
            if position == len(lines) - 1:  # no trailing newline: the write was cut
                torn = True
                break
            raise EvidenceError("the journal holds an unreadable line before its end") from None
        events.append(event)
    return events, torn


def replay_journal(path: Path) -> JournalState:
    state = JournalState()
    for event in read_journal(path)[0]:
        state.apply(event)
    return state


class JournalWriter:
    """Appends fsynced events and keeps the live ``JournalState`` in step. Repairs a torn tail on open."""

    def __init__(self, path: Path, run_id: str, *, clock: Callable[[], datetime] | None = None) -> None:
        self._path = path
        self._run_id = run_id
        self._clock = clock or (lambda: datetime.now(timezone.utc))  # noqa: UP017 - Python 3.10
        events, torn = read_journal(path)
        self.state = JournalState()
        for event in events:
            self.state.apply(event)
        if self.state.run_id is not None and self.state.run_id != run_id:
            raise EvidenceError("the journal belongs to a different run")
        # Only a journal that replays cleanly is touched. The next append must start on a new line:
        #   a torn final record (a cut write) is truncated back to the last newline, byte for byte;
        #   a valid final record that merely lacks its newline keeps its bytes and gets the newline.
        data = path.read_bytes() if path.exists() else b""
        self.repaired_torn_tail = torn
        self.repaired_missing_newline = False
        if torn:
            path.write_bytes(data[:data.rfind(b"\n") + 1])
        elif data and not data.endswith(b"\n"):
            with open(path, "ab") as handle:
                handle.write(b"\n")
                handle.flush()
                os.fsync(handle.fileno())
            self.repaired_missing_newline = True
        self.resumed = bool(events)
        self._seq = len(events)
        self._file = open(path, "ab")  # noqa: SIM115 - held open for the whole run, closed by close()

    def append(self, event: str, **fields: Any) -> dict[str, Any]:
        if event not in EVENTS:
            raise EvidenceError("unknown journal event")
        record = {"seq": self._seq + 1, "ts": utc_iso(self._clock()), "run_id": self._run_id, "event": event, **fields}
        self.state.apply(record)  # refuses an out-of-order event before anything reaches the file
        self._seq += 1
        self._file.write(_canonical(record).encode("utf-8") + b"\n")
        self._file.flush()
        os.fsync(self._file.fileno())
        return record

    def close(self) -> None:
        if not self._file.closed:
            self._file.close()


class EvidenceFiles:
    """The three evidence files of one run, all inside one directory outside Git."""

    def __init__(self, directory: Path) -> None:
        self.directory = ensure_outside_git(Path(directory))
        self.directory.mkdir(parents=True, exist_ok=True)
        self.journal_path = self.directory / JOURNAL_NAME
        self.prompts_path = self.directory / PROMPTS_NAME
        self.raw_answers_path = self.directory / RAW_ANSWERS_NAME
        for path in (self.prompts_path, self.raw_answers_path):
            self._repair_torn_tail(path)

    @staticmethod
    def _repair_torn_tail(path: Path) -> None:
        """Drop bytes after the last newline (a write cut by a crash) so the next append starts a clean line."""
        if not path.exists():
            return
        data = path.read_bytes()
        cut = data.rfind(b"\n") + 1
        if cut != len(data):
            path.write_bytes(data[:cut])

    @staticmethod
    def _append(path: Path, obj: dict[str, Any]) -> None:
        with open(path, "ab") as handle:
            handle.write(_canonical(obj).encode("utf-8") + b"\n")
            handle.flush()
            os.fsync(handle.fileno())

    def write_prompt(self, question_id: str, invocation_index: int, system: str, user: str) -> None:
        self._append(self.prompts_path, {"question_id": question_id, "invocation_index": invocation_index,
                                         "system_message": system, "user_message": user})

    def write_raw_answer(self, question_id: str, invocation_index: int, content: str) -> None:
        self._append(self.raw_answers_path, {"question_id": question_id, "invocation_index": invocation_index,
                                             "content": content})

    def read_prompts(self, question_id: str) -> dict[int, tuple[str, str]]:
        rows = self._read(self.prompts_path, ("system_message", "user_message"))
        return {row["invocation_index"]: (row["system_message"], row["user_message"])
                for row in rows if row["question_id"] == question_id}

    def read_raw_answers(self, question_id: str) -> dict[int, str]:
        rows = self._read(self.raw_answers_path, ("content",))
        return {row["invocation_index"]: row["content"] for row in rows if row["question_id"] == question_id}

    @staticmethod
    def _read(path: Path, text_fields: tuple[str, ...]) -> list[dict[str, Any]]:
        """Every line must be a well-formed record; only a final line without its newline (a torn write) is
        tolerated. A bad or repeated record anywhere else is an integrity failure, never a missing record."""
        if not path.exists():
            return []
        rows: list[dict[str, Any]] = []
        seen: set[tuple[str, int]] = set()
        segments = path.read_bytes().split(b"\n")
        for raw in segments[:-1]:  # the last segment is "" or a torn partial line
            try:
                row = json.loads(raw.decode("utf-8"))
            except ValueError:
                raise EvidenceError("an evidence file holds an unreadable line before its end") from None
            ok = (type(row) is dict and type(row.get("question_id")) is str
                  and type(row.get("invocation_index")) is int and row["invocation_index"] >= 1
                  and all(type(row.get(name)) is str for name in text_fields))
            if not ok:
                raise EvidenceError("an evidence file holds a malformed record")
            key = (row["question_id"], row["invocation_index"])
            if key in seen:
                raise EvidenceError("an evidence file repeats a record")
            seen.add(key)
            rows.append(row)
        return rows


# ---------- the provider wrapper ----------

class BudgetGate(Protocol):
    """The run token budget as the wrapper sees it (implemented by ``rag_run_controls.RunTokenBudget``)."""

    def reserve_for(self, system_message: str, user_message: str) -> int: ...

    def admits(self, state: JournalState, reserved: int) -> bool: ...

    def admits_question(self, state: JournalState, calls_still_possible: int) -> bool: ...


class ExecutionGate(Protocol):
    """Refuses provider execution: ``verify`` returns when the runtime is the one the preflight verified and raises
    otherwise (``rag_run_prep.PreflightIdentityGate``)."""

    def verify(self) -> None: ...


class ExecutionRefused(Exception):
    """The execution gate refused a provider invocation. Carries no detail: nothing about the cause is exposed."""


class CapturingProvider:
    """Wraps a ``ChatProvider``; enforces the run cap, the per-question limit and (when given) the run token budget
    at every invocation, and keeps consecutive provider calls at least ``min_call_interval_seconds`` apart."""

    def __init__(self, inner: ChatProvider, journal: JournalWriter, evidence: EvidenceFiles, *,
                 call_cap: int = PROVIDER_CALL_CAP, max_calls_per_question: int = MAX_CALLS_PER_QUESTION,
                 clock: Callable[[], float] = time.perf_counter, budget_gate: BudgetGate | None = None,
                 execution_gate: ExecutionGate | None = None, min_call_interval_seconds: float = 0.0,
                 sleep: Callable[[float], None] = time.sleep) -> None:
        if type(call_cap) is not int or not 1 <= call_cap <= PROVIDER_CALL_CAP:
            raise ValueError(f"call_cap must be an int from 1 to {PROVIDER_CALL_CAP}")
        if type(max_calls_per_question) is not int or not 1 <= max_calls_per_question <= MAX_CALLS_PER_QUESTION:
            raise ValueError(f"max_calls_per_question must be an int from 1 to {MAX_CALLS_PER_QUESTION}")
        if (isinstance(min_call_interval_seconds, bool) or not isinstance(min_call_interval_seconds, (int, float))
                or not math.isfinite(min_call_interval_seconds) or min_call_interval_seconds < 0):
            raise ValueError("min_call_interval_seconds must be a finite number >= 0")
        self._inner = inner
        self._journal = journal
        self._evidence = evidence
        self._cap = call_cap
        self._per_question = max_calls_per_question
        self._clock = clock
        self._gate = budget_gate
        self._execution_gate = execution_gate
        self._min_interval = float(min_call_interval_seconds)
        self._sleep = sleep
        self._last_call_start: float | None = None  # clock reading when the previous provider call started (this process)
        self._question_id: str | None = None

    @property
    def call_cap(self) -> int:
        return self._cap

    def remaining_capacity(self) -> int:
        return self._cap - self._journal.state.calls_started

    def admission_refusal(self, question_id: str) -> str | None:
        """Why a question may not start, or None. The provider-call cap ("capacity") is conservative: both of the
        question's possible calls must still fit. The token budget ("budget") needs only the first call to fit; a retry
        is never reserved in advance and is checked by the call-level gate immediately before it is made."""
        state = self._journal.state
        still_possible = self._per_question - state.question(question_id).calls_started
        if self.remaining_capacity() < still_possible:
            return "capacity"
        if self._gate is not None and not self._gate.admits_question(state, still_possible):
            return "budget"
        return None

    def _verify_execution(self) -> None:
        if self._execution_gate is not None:
            try:
                self._execution_gate.verify()
            except Exception:
                raise ExecutionRefused("provider execution refused: the runtime identity is not verified") from None

    def _wait_for_interval(self) -> int:
        """Sleep until ``min_call_interval_seconds`` have passed since the previous call started; return the wait in
        milliseconds (0 if none was needed). The elapsed time already includes any ``retry-after`` sleep the pipeline
        took before a retry, so the wait satisfies both. The first call of a process, and a zero interval, never wait."""
        if self._min_interval <= 0 or self._last_call_start is None:
            return 0
        remaining = self._min_interval - (self._clock() - self._last_call_start)
        if remaining <= 0:
            return 0
        self._sleep(remaining)
        return _ms(remaining)

    def can_admit_question(self, question_id: str) -> bool:
        return self.admission_refusal(question_id) is None

    def begin_question(self, question_id: str) -> None:
        if self._question_id is not None:
            raise EvidenceError("a question is already in progress")
        self._question_id = question_id

    def end_question(self) -> None:
        self._question_id = None

    def generate(self, system_message: str, user_message: str) -> ProviderResult:
        # First thing, before anything is journaled or any provider is reached: every path that invokes the provider
        # (a fresh run, a resumed journal, any driver) passes through here, so the gate cannot be bypassed.
        self._verify_execution()
        question_id = self._question_id
        if question_id is None:
            raise EvidenceError("the provider was invoked outside a question")
        state = self._journal.state
        q = state.question(question_id)
        index = len(q.invocations) + 1
        reserved = None if self._gate is None else self._gate.reserve_for(system_message, user_message)
        if state.calls_started >= self._cap:  # decided before anything is journaled or waited for
            reason = "run_cap"
        elif q.calls_started >= self._per_question:
            reason = "question_limit"
        elif self._gate is not None and not self._gate.admits(state, reserved):
            reason = "run_budget"
        else:
            reason = None
        if reason is not None:
            self._journal.append("invocation", question_id=question_id, invocation_index=index)
            self._journal.append("call_refused", question_id=question_id, invocation_index=index, reason=reason)
            return rejected(codes.PROVIDER_REJECTED)  # the pipeline settles it atomically with charge 0
        waited_ms = self._wait_for_interval()  # only a call that will be made waits: a refusal returned above
        self._verify_execution()  # again: the wait left a gap since the first check; a refusal here journals nothing
        self._journal.append("invocation", question_id=question_id, invocation_index=index)
        call_index = q.calls_started + 1
        self._journal.append("call_started", question_id=question_id, invocation_index=index,
                             call_index=call_index, system_sha256=sha256_text(system_message),
                             user_sha256=sha256_text(user_message), reserved_tokens=reserved, wait_ms=waited_ms)
        self._evidence.write_prompt(question_id, index, system_message, user_message)  # before the call
        started = self._clock()
        self._last_call_start = started  # set before the call, so a call that raises still counts as a start
        try:
            result = self._inner.generate(system_message, user_message)
            if type(result) is not ProviderResult:
                raise TypeError("the provider did not return a ProviderResult")
        except BaseException as exc:
            self._journal.append("call_finished", question_id=question_id, invocation_index=index,
                                 result_kind="raised", error_code=None, prompt_tokens=None,
                                 completion_tokens=None, generate_ms=_ms(self._clock() - started),
                                 retry_after_ms=None, raised_class=type(exc).__name__,
                                 raw_answer_sha256=None, raw_answer_chars=None)
            raise
        elapsed = _ms(self._clock() - started)
        usage = result.usage
        raw_hash = raw_chars = None
        if result.kind is ProviderResultKind.COMPLETED:
            self._evidence.write_raw_answer(question_id, index, result.content)
            raw_hash, raw_chars = sha256_text(result.content), len(result.content)
        self._journal.append(
            "call_finished", question_id=question_id, invocation_index=index, result_kind=result.kind.value,
            error_code=result.error_code, prompt_tokens=None if usage is None else usage.prompt_tokens,
            completion_tokens=None if usage is None else usage.completion_tokens, generate_ms=elapsed,
            retry_after_ms=result.retry_after_ms, raised_class=None, raw_answer_sha256=raw_hash,
            raw_answer_chars=raw_chars)
        return result


def _ms(seconds: float) -> int:
    return max(0, round(seconds * 1000))
