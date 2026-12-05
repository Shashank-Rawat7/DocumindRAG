"""CP5 step 3: runner and command line of the V1 vs V3 experiment.

    venv\\Scripts\\python.exe scripts\\cp5_tag_experiment.py            (dry run, the default)
    venv\\Scripts\\python.exe scripts\\cp5_tag_experiment.py --pilot    (dry run of the pilot)
    venv\\Scripts\\python.exe scripts\\cp5_tag_experiment.py --execute-live ^
        --out-dir D:\\DocuMindBackups\\cp5_pilot --pilot --max-calls 28 --max-tokens 80000 ^
        --daily-budget <tokens>

A dry run builds every prompt and prints the plan. It builds no chat settings and no
provider and writes no file. Provider calls happen only with ``--execute-live``.

Importing the application's prompt code does load its base settings (``.env`` included) and
creates a database engine, as any use of ``app`` does. Nothing here connects to a database,
so the application's daily quota is NOT applied; the limits here are the only ones.

Safety limits of a live run
---------------------------
* ``--max-calls`` and ``--max-tokens`` are required, bounded by hard ceilings, and counted
  over all sessions of one output directory. Retries use up calls too, so give
  ``--max-calls`` some room above the planned number, or one rate limit leaves the run short.
* A call starts only if its reservation (estimated prompt + completion cap) still fits.
* Every attempt counts AT LEAST its reservation against every token limit, whatever happened:
  completed, unusable, uncertain, rejected, rate limited or interrupted. Reported usage counts
  instead when it is larger. This is deliberately stricter than the database settlement and is
  not what the provider bills; reported usage is kept separately in the evidence.
  Retries therefore need room under ``--max-tokens`` as well as under ``--max-calls``.
* The first rate limit stops the run; there is no retry inside a session. So do three
  consecutive calls that did not complete.
* Calls start at least 14 seconds apart, and no rolling 60 seconds reserves more than
  ``--tpm-limit`` tokens (see ``tag_experiment_pacing``). A call that alone exceeds it is
  refused before anything starts.
* ``--daily-budget`` is required: the tokens this directory may reserve in any 24 hours,
  INCLUDING what it already reserved in the last 24. Take it from the provider's Limits page;
  usage elsewhere is invisible here, so run nothing else on the account. Reservations are
  journaled before each call, so a restart cannot reset the count. Every attempt counts,
  rejected, rate-limited and interrupted ones included.
* After a rate limit the run stops and records ``retry-after``; resuming before it has passed
  makes no call. The adapter reports it only up to 15 seconds: a longer, missing or invalid
  value is recorded as unknown, and the operator decides when to resume.
* One session at a time (lock file). Output must be outside the repository.

Resume
------
``records.jsonl`` is the append-only evidence: one line before each call and one after it.
Before anything else a session validates all of it (``validate_events``). Inconsistent
evidence is refused: no provider is built and no file is changed.
Running the same command again continues. A call that was rate limited or rejected is tried
again (nothing was generated). Completed, unusable, uncertain and interrupted calls are never
repeated, so no answer is ever resampled. ``scores.jsonl`` and ``summary.json`` are derived
from the evidence and rewritten at the end of each session. A directory can be resumed only
with the same messages, order, model and limits.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import time
from collections.abc import Callable, Iterator, Mapping, Sequence
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Final

from app.core.chat_config import MAX_COMPLETION_TOKENS
from app.rag import (
    chat_answer_tags,
    chat_citations,
    chat_prompt,
)
from app.rag import (
    tag_experiment as experiment,
)
from app.rag import (
    tag_experiment_pacing as pacing,
)
from app.rag.chat_provider import (
    ChatProvider,
    ProviderResult,
    ProviderResultKind,
    ProviderUsage,
)
from app.rag.evaluation import rag_abstention
from app.rag.evaluation.rag_run_controls import settled_charge

REPEATS: Final = 2
PILOT_REPEATS: Final = 1
# 36 cases x 2 prompts x 2 repeats = 144 planned, plus room to retry rate-limited calls.
HARD_MAX_CALLS: Final = 160
HARD_MAX_TOKENS: Final = 300_000
MAX_CONSECUTIVE_FAILURES: Final = 3

MANIFEST_NAME: Final = "manifest.json"
RECORDS_NAME: Final = "records.jsonl"
SCORES_NAME: Final = "scores.jsonl"
SUMMARY_NAME: Final = "summary.json"
LOCK_NAME: Final = "run.lock"

# Outcomes where nothing was generated, so a later session may try the call again.
RETRYABLE: Final = frozenset({"rate_limited", "rejected"})
INTERRUPTED: Final = "interrupted"

EXIT_OK: Final = 0
EXIT_STOPPED: Final = 1
EXIT_REFUSED: Final = 2

REPO_ROOT: Final = Path(__file__).resolve().parents[2]


class RunRefused(Exception):
    """Nothing was called. The message carries no secret, path content or answer text."""


@dataclass(frozen=True, slots=True)
class PlannedCall:
    case_id: str
    repeat: int
    variant: str

    @property
    def key(self) -> tuple[str, int, str]:
        return (self.case_id, self.repeat, self.variant)


# ---------- plan ----------


def pilot_cases(cases: Sequence[experiment.Case]) -> tuple[experiment.Case, ...]:
    """The first case of each category."""
    first: dict[str, experiment.Case] = {}
    for case in cases:
        first.setdefault(case.category, case)
    return tuple(first.values())


def build_schedule(
    cases: Sequence[experiment.Case], repeats: int
) -> tuple[PlannedCall, ...]:
    """Paired calls, back to back. Which prompt goes first alternates from case to case,
    and flips for the same case on the next repeat."""
    schedule: list[PlannedCall] = []
    for repeat in range(1, repeats + 1):
        for index, case in enumerate(cases):
            order = experiment.VARIANTS
            if (index + repeat - 1) % 2:
                order = order[::-1]
            schedule.extend(PlannedCall(case.case_id, repeat, v) for v in order)
    return tuple(schedule)


def prepare_all(
    cases: Sequence[experiment.Case],
) -> dict[tuple[str, str], experiment.Prepared]:
    return {
        (case.case_id, variant): experiment.prepare(case, variant)
        for case in cases
        for variant in experiment.VARIANTS
    }


def reservation(prepared: experiment.Prepared) -> int:
    return prepared.prompt.reservation_tokens


def dry_run_lines(
    cases: Sequence[experiment.Case],
    repeats: int,
    tpm_limit: int = pacing.DEFAULT_TPM_LIMIT,
    daily_budget: int = pacing.PUBLISHED_TPD,
) -> list[str]:
    prepared = prepare_all(cases)
    schedule = build_schedule(cases, repeats)
    calls = [prepared[(c.case_id, c.variant)] for c in schedule]
    lines = ["case           kept v1/v3  expected v1/v3       est. prompt v1/v3"]
    for case in cases:
        one, three = (prepared[(case.case_id, v)] for v in experiment.VARIANTS)
        lines.append(
            f"{case.case_id:14} {len(one.expected.retained)}/"
            f"{len(three.expected.retained)}         "
            f"{one.expected.label.value + '/' + three.expected.label.value:20} "
            f"{one.prompt.estimated_prompt_tokens}/"
            f"{three.prompt.estimated_prompt_tokens}"
        )
    estimated = sum(p.prompt.estimated_prompt_tokens for p in calls)
    reserved = sum(reservation(p) for p in calls)
    lines += [
        f"cases: {len(cases)}, repeats: {repeats}, provider calls planned: {len(schedule)}",
        f"estimated prompt tokens: {estimated}; with every completion at its cap: {reserved}",
        f"pacing assumed: {tpm_limit} tokens per rolling minute, {daily_budget} per 24 hours",
    ]
    plan = pacing.simulate([reservation(p) for p in calls], tpm_limit, daily_budget)
    if plan is None:
        lines.append("this plan cannot run: a single call exceeds one of these limits")
    else:
        seconds, windows = plan
        lines.append(
            f"estimated pacing time: about {round(seconds / 60)} minutes (replies and "
            f"failures not included); 24-hour budget windows needed: {windows}"
        )
    lines.append("dry run: no provider was created and nothing was written")
    return lines


# ---------- files ----------


def _now() -> str:
    return pacing.format_time(pacing.now_ms(time.time))


def check_out_dir(out_dir: Path) -> Path:
    if not out_dir.is_absolute() or not out_dir.is_dir():
        raise RunRefused("--out-dir must be an existing directory given as a full path")
    resolved = out_dir.resolve()
    if resolved == REPO_ROOT or resolved.is_relative_to(REPO_ROOT):
        raise RunRefused("--out-dir must be outside the repository")
    return resolved


@contextmanager
def locked(out_dir: Path) -> Iterator[None]:
    path = out_dir / LOCK_NAME
    try:
        handle = os.open(path, os.O_CREAT | os.O_EXCL | os.O_WRONLY)
    except FileExistsError:
        raise RunRefused(
            f"{LOCK_NAME} exists: another session is running, or one crashed. Delete it "
            "only when no session is running"
        ) from None
    os.close(handle)
    try:
        yield
    finally:
        path.unlink(missing_ok=True)


def _damaged(detail: str) -> RunRefused:
    # Line numbers and field names only: never content from the file.
    return RunRefused(
        f"{RECORDS_NAME} is damaged or inconsistent ({detail}); nothing was changed"
    )


def _strict_json(text: str) -> Any:
    """JSON without duplicate keys, NaN or Infinity. Raises ``ValueError``."""

    def unique(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
        found = dict(pairs)
        if len(found) != len(pairs):
            raise ValueError("duplicate key")
        return found

    def refuse(constant: str) -> None:
        raise ValueError("non-finite number")

    return json.loads(text, object_pairs_hook=unique, parse_constant=refuse)


def read_events(path: Path) -> list[dict[str, Any]]:
    """The lines as objects. Their meaning is checked by ``validate_events``."""
    if not path.exists():
        return []
    try:
        text = path.read_bytes().decode("utf-8")
        if text and not text.endswith("\n"):
            raise ValueError("unterminated line")
        events = [_strict_json(line) for line in text.split("\n")[:-1]]
    except (OSError, ValueError, RecursionError):
        raise _damaged("unreadable") from None
    if not all(isinstance(event, dict) for event in events):
        raise _damaged("a line is not an object")
    return events


_CALL_KEYS: Final = ("event", "case_id", "repeat", "variant", "at")
_STARTED_KEYS: Final = frozenset(
    {*_CALL_KEYS, "position", "reserved", "tpm_limit", "daily_budget"}
)
_FINISHED_KEYS: Final = frozenset(
    {
        *_CALL_KEYS,
        "outcome",
        "error_code",
        "usage",
        "charged",
        "likely_truncated",
        "answer",
        "retry_after_ms",
    }
)


def _is_int(value: object, expected: int | None = None) -> bool:
    # type() rather than isinstance(): bool is a subclass of int, and 1.0 == 1.
    return type(value) is int and (expected is None or value == expected)


def _check_result(event: Mapping[str, Any], reserved: int, line: int) -> None:
    """A finished call must be one ``_finished_event`` could have written."""
    usage = event["usage"]
    try:
        if usage is not None:
            if set(usage) != {"prompt_tokens", "completion_tokens"}:
                raise ValueError("usage fields")
            usage = ProviderUsage(usage["prompt_tokens"], usage["completion_tokens"])
        if type(event["error_code"]) not in (str, type(None)):
            raise TypeError("error code")
        # The provider contract: which outcomes carry an answer, usage and which codes.
        result = ProviderResult(
            ProviderResultKind(event["outcome"]),
            content=event["answer"],
            usage=usage,
            error_code=event["error_code"],
            retry_after_ms=event["retry_after_ms"],
        )
    except (TypeError, ValueError, AttributeError):
        raise _damaged(f"line {line}: impossible result") from None
    expected = _finished_event(
        PlannedCall(event["case_id"], event["repeat"], event["variant"]),
        result,
        reserved,
        event["at"],
    )
    if not _is_int(event["charged"], expected["charged"]):
        raise _damaged(f"line {line}: wrong charge")
    if event["likely_truncated"] is not expected["likely_truncated"]:
        raise _damaged(f"line {line}: wrong truncation flag")


def validate_events(
    events: Sequence[Mapping[str, Any]],
    schedule: Sequence[PlannedCall],
    prepared: Mapping[tuple[str, str], experiment.Prepared],
    *,
    max_calls: int,
    max_tokens: int,
) -> None:
    """Refuse evidence that this runner could not have written for this schedule.

    Timestamps (UTC, never earlier than the line before); at each start, 14 seconds since
    the previous one and room under the per-minute and daily limits recorded with it;
    schema of each event; transitions (a result directly follows its own start; first
    attempts happen in schedule order; only a rate-limited or rejected call starts again);
    the reservation; the charge; and both limits at every start. It cannot detect an edit
    that keeps all of these true, such as a changed answer text.
    """
    positions = {call.key: index for index, call in enumerate(schedule)}
    outcomes: dict[tuple[str, int, str], str | None] = {}  # None: no result recorded
    open_call: tuple[tuple[str, int, str], int] | None = None  # key, reservation
    calls = tokens = 0
    ledger: pacing.Ledger = []
    previous = 0  # time of the line before
    for line, event in enumerate(events, start=1):
        kind = event.get("event")
        if kind not in ("call_started", "call_finished"):
            raise _damaged(f"line {line}: unknown event type")
        starting = kind == "call_started"
        if set(event) != (_STARTED_KEYS if starting else _FINISHED_KEYS):
            raise _damaged(f"line {line}: wrong fields")
        if not (
            type(event["case_id"]) is str
            and type(event["variant"]) is str
            and _is_int(event["repeat"])
        ):
            raise _damaged(f"line {line}: wrong field type")
        try:
            at = pacing.parse_time(event["at"])
        except ValueError:
            raise _damaged(f"line {line}: bad timestamp") from None
        if at < previous:
            raise _damaged(f"line {line}: time goes backwards")
        previous = at
        key = _key(event)
        if key not in positions:
            raise _damaged(f"line {line}: a call that is not in the schedule")
        if starting:
            if open_call is not None:
                # The earlier call was interrupted: its reservation stays counted.
                tokens += open_call[1]
                open_call = None
            if key in outcomes:
                if outcomes[key] not in RETRYABLE:
                    raise _damaged(f"line {line}: a call that may not be repeated")
            elif positions[key] != len(outcomes):
                raise _damaged(f"line {line}: a call out of order")
            reserved = reservation(prepared[(key[0], key[2])])
            if not _is_int(event["position"], positions[key]):
                raise _damaged(f"line {line}: wrong position")
            if not _is_int(event["reserved"], reserved):
                raise _damaged(f"line {line}: wrong reservation")
            if calls + 1 > max_calls or tokens + reserved > max_tokens:
                raise _damaged(f"line {line}: a call beyond the limits")
            tpm, daily = event["tpm_limit"], event["daily_budget"]
            if not (
                _is_int(tpm)
                and 1 <= tpm <= pacing.PUBLISHED_TPM
                and _is_int(daily)
                and daily >= 1
            ):
                raise _damaged(f"line {line}: bad pacing limits")
            if ledger and at - ledger[-1][0] < pacing.MIN_INTERVAL_MS:
                raise _damaged(f"line {line}: a call started too soon")
            if pacing.used(ledger, at, pacing.MINUTE_MS) + reserved > tpm:
                raise _damaged(f"line {line}: beyond the per-minute limit")
            if pacing.used(ledger, at, pacing.DAY_MS) + reserved > daily:
                raise _damaged(f"line {line}: beyond the daily budget")
            ledger.append([at, reserved])
            calls += 1
            outcomes[key] = None
            open_call = (key, reserved)
        else:
            if open_call is None or open_call[0] != key:
                raise _damaged(f"line {line}: a result without its start")
            _check_result(event, open_call[1], line)
            tokens += event["charged"]
            pacing.settle(ledger, event["charged"])
            outcomes[key] = event["outcome"]
            open_call = None


def load_journal(
    path: Path,
    schedule: Sequence[PlannedCall],
    prepared: Mapping[tuple[str, str], experiment.Prepared],
    *,
    max_calls: int,
    max_tokens: int,
) -> JournalState:
    """Read, validate, then count. The only way evidence becomes counts."""
    events = read_events(path)
    validate_events(
        events, schedule, prepared, max_calls=max_calls, max_tokens=max_tokens
    )
    return replay(events)


def append_event(path: Path, event: Mapping[str, Any]) -> None:
    with path.open("a", encoding="utf-8", newline="\n") as handle:
        handle.write(json.dumps(event) + "\n")  # ASCII-escaped: any text can be stored
        handle.flush()
        os.fsync(handle.fileno())


@dataclass(slots=True)
class JournalState:
    started: dict[tuple[str, int, str], dict[str, Any]]  # latest start per call
    finished: dict[tuple[str, int, str], dict[str, Any]]  # latest result per call
    calls: int = 0
    tokens: int = 0


def _key(event: Mapping[str, Any]) -> tuple[str, int, str]:
    return (event["case_id"], event["repeat"], event["variant"])


def replay(events: Sequence[Mapping[str, Any]]) -> JournalState:
    """Rebuild counts from the evidence. An unfinished call counts its reservation."""
    state = JournalState({}, {})
    pending: dict[tuple[str, int, str], int] = {}
    for event in events:
        key = _key(event)
        if event["event"] == "call_started":
            state.calls += 1
            state.tokens += pending.pop(key, 0)
            pending[key] = event["reserved"]
            state.started[key] = dict(event)
            state.finished.pop(key, None)
        else:
            state.tokens += event["charged"]
            pending.pop(key, None)
            state.finished[key] = dict(event)
    state.tokens += sum(pending.values())
    return state


def is_settled(state: JournalState, key: tuple[str, int, str]) -> bool:
    """True when the call must not be made (again)."""
    if key not in state.started:
        return False
    finished = state.finished.get(key)
    return finished is None or finished["outcome"] not in RETRYABLE


# ---------- run ----------


def _finished_event(
    planned: PlannedCall, result: ProviderResult, reserved: int, at: str
) -> dict[str, Any]:
    usage = result.usage
    prompt_tokens = None if usage is None else usage.prompt_tokens
    completion_tokens = None if usage is None else usage.completion_tokens
    return {
        "event": "call_finished",
        "case_id": planned.case_id,
        "repeat": planned.repeat,
        "variant": planned.variant,
        "at": at,
        "outcome": result.kind.value,
        "error_code": result.error_code,
        "usage": None
        if usage is None
        else {"prompt_tokens": prompt_tokens, "completion_tokens": completion_tokens},
        # Counted against the limits: never below the reservation (see the module docstring).
        "charged": max(
            reserved,
            settled_charge(
                result.kind.value, prompt_tokens, completion_tokens, reserved
            ),
        ),
        # The adapter does not report finish_reason; a refused answer that used the whole
        # completion cap was almost certainly cut off.
        "likely_truncated": result.kind is ProviderResultKind.UNUSABLE
        and completion_tokens is not None
        and completion_tokens >= MAX_COMPLETION_TOKENS,
        "answer": result.content,
        # None unless rate limited with a value the adapter accepts.
        "retry_after_ms": result.retry_after_ms,
    }


def preflight(
    records: Path,
    schedule: Sequence[PlannedCall],
    prepared: Mapping[tuple[str, str], experiment.Prepared],
    *,
    max_calls: int,
    max_tokens: int,
    tpm_limit: int,
    clock: Callable[[], float],
) -> tuple[JournalState, list[dict[str, Any]]]:
    """Everything that can refuse a session without a provider."""
    state = load_journal(
        records, schedule, prepared, max_calls=max_calls, max_tokens=max_tokens
    )
    events = read_events(records)
    if events and pacing.now_ms(clock) < pacing.parse_time(events[-1]["at"]):
        raise RunRefused("the clock is earlier than the last recorded event")
    for planned in schedule:
        if not is_settled(state, planned.key):
            reserved = reservation(prepared[(planned.case_id, planned.variant)])
            if reserved > tpm_limit:
                raise RunRefused(
                    f"{planned.case_id} {planned.variant} reserves {reserved} tokens, "
                    "more than --tpm-limit"
                )
    return state, events


def _retry_after_pending(events: Sequence[Mapping[str, Any]], now: int) -> bool:
    last = events[-1] if events else {}
    delay = last.get("retry_after_ms")
    return delay is not None and now < pacing.parse_time(last["at"]) + delay


def run_calls(
    schedule: Sequence[PlannedCall],
    prepared: Mapping[tuple[str, str], experiment.Prepared],
    provider: ChatProvider,
    records: Path,
    *,
    max_calls: int,
    max_tokens: int,
    daily_budget: int,
    tpm_limit: int = pacing.DEFAULT_TPM_LIMIT,
    sleep: Callable[[float], None] = time.sleep,
    clock: Callable[[], float] = time.time,
) -> str:
    """Make the calls still owed, in order. Returns why it stopped.

    ``completed``: every planned call has a final result. ``incomplete``: the end was reached
    but some were rejected. Otherwise ``call_cap``, ``token_cap``, ``daily_budget``,
    ``rate_limited``, ``retry_after_pending`` or ``consecutive_failures``. An exception from
    the provider leaves the call recorded as started (reserved, never repeated) and
    propagates; ``main`` reports its class name.
    """
    limits = {"max_calls": max_calls, "max_tokens": max_tokens}
    state, events = preflight(
        records, schedule, prepared, tpm_limit=tpm_limit, clock=clock, **limits
    )
    if _retry_after_pending(events, pacing.now_ms(clock)):
        return "retry_after_pending"
    ledger = pacing.ledger_of(events)
    latest = pacing.parse_time(events[-1]["at"]) if events else 0
    calls, tokens, failures = state.calls, state.tokens, 0
    for position, planned in enumerate(schedule):
        if is_settled(state, planned.key):
            continue
        item = prepared[(planned.case_id, planned.variant)]
        reserved = reservation(item)
        if calls + 1 > max_calls:
            return "call_cap"
        if tokens + reserved > max_tokens:
            return "token_cap"
        now = pacing.now_ms(clock)
        # Not waited for: that could take hours. The operator resumes later.
        if pacing.used(ledger, now, pacing.DAY_MS) + reserved > daily_budget:
            return "daily_budget"
        while (wait := pacing.wait_ms(ledger, now, reserved, tpm_limit)) > 0:
            sleep(wait / 1000)
            now = pacing.now_ms(clock)
        if now < latest:
            raise RunRefused("the clock went backwards during the session")
        # Written and synced BEFORE the call: the reservation survives a crash.
        append_event(
            records,
            {
                "event": "call_started",
                "case_id": planned.case_id,
                "repeat": planned.repeat,
                "variant": planned.variant,
                "at": pacing.format_time(now),
                "position": position,
                "reserved": reserved,
                "tpm_limit": tpm_limit,
                "daily_budget": daily_budget,
            },
        )
        ledger.append([now, reserved])
        result = provider.generate(item.prompt.system_message, item.prompt.user_message)
        latest = max(now, pacing.now_ms(clock))
        event = _finished_event(planned, result, reserved, pacing.format_time(latest))
        append_event(records, event)
        pacing.settle(ledger, event["charged"])
        calls += 1
        tokens += event["charged"]
        if result.kind is ProviderResultKind.RATE_LIMITED:
            return "rate_limited"
        failures = 0 if result.kind is ProviderResultKind.COMPLETED else failures + 1
        if failures >= MAX_CONSECUTIVE_FAILURES:
            return "consecutive_failures"
    state = load_journal(records, schedule, prepared, **limits)
    done = all(is_settled(state, planned.key) for planned in schedule)
    return "completed" if done else "incomplete"


def score_rows(
    schedule: Sequence[PlannedCall],
    prepared: Mapping[tuple[str, str], experiment.Prepared],
    state: JournalState,
) -> list[dict[str, Any]]:
    """One row per call that was started, derived from the evidence alone."""
    rows = []
    for planned in schedule:
        if planned.key not in state.started:
            continue
        item = prepared[(planned.case_id, planned.variant)]
        finished = state.finished.get(planned.key)
        expected = item.expected
        completed = finished is not None and finished["outcome"] == "completed"
        rows.append(
            {
                "case_id": planned.case_id,
                "category": item.case.category,
                "repeat": planned.repeat,
                "variant": planned.variant,
                "position": state.started[planned.key]["position"],
                "outcome": INTERRUPTED if finished is None else finished["outcome"],
                "usage": None if finished is None else finished["usage"],
                "likely_truncated": bool(finished and finished["likely_truncated"]),
                "estimated_prompt_tokens": item.prompt.estimated_prompt_tokens,
                "expected": {
                    "label": expected.label.value,
                    "retained": list(expected.retained),
                    "dropped": list(expected.dropped),
                    "available_facts": list(expected.available_facts),
                    "unavailable_facts": list(expected.unavailable_facts),
                    "unanswerable_parts": list(expected.unanswerable_parts),
                    "fact_markers": {
                        k: sorted(v) for k, v in expected.fact_markers.items()
                    },
                    "gap_required": expected.gap_required,
                },
                "scores": experiment.score_answer(item, finished["answer"])
                if completed
                else None,
            }
        )
    return rows


def _write(path: Path, text: str) -> None:
    temporary = path.with_name(path.name + ".tmp")
    temporary.write_text(text, encoding="utf-8", newline="\n")
    os.replace(temporary, path)


def scoring_code_sha256() -> dict[str, str]:
    """Recorded with each summary: scores are derived, so this code may be corrected."""
    return {
        module.__name__: experiment.cases_sha256(Path(module.__file__).read_bytes())
        for module in (experiment, chat_citations, chat_answer_tags, rag_abstention)
    }


def build_identity(
    *,
    cases_hash: str,
    schedule: Sequence[PlannedCall],
    prepared: Mapping[tuple[str, str], experiment.Prepared],
    max_calls: int,
    max_tokens: int,
) -> dict[str, Any]:
    """What must not change between the sessions of one experiment: what is sent, in what
    order and under which limits. The manifest adds ``provider``: to which model."""
    order = json.dumps([call.key for call in schedule])
    messages = json.dumps(
        [
            (key, item.prompt.system_message, item.prompt.user_message)
            for key, item in sorted(prepared.items())
        ]
    )
    return {
        "experiment": "cp5-step3-v1-vs-v3",
        "cases_sha256": cases_hash,
        "planned_calls": len(schedule),
        "call_order_sha256": hashlib.sha256(order.encode()).hexdigest(),
        "prompt_sha256": {
            name: hashlib.sha256(text.encode("utf-8")).hexdigest()
            for name, text in (
                ("v1", chat_prompt.SYSTEM_PROMPT_V1),
                ("v3", chat_prompt.SYSTEM_PROMPT_V3),
            )
        },
        "messages_sha256": hashlib.sha256(messages.encode()).hexdigest(),
        "max_completion_tokens": MAX_COMPLETION_TOKENS,
        "prompt_token_budget": {
            name: chat_prompt.prompt_token_budget(name) for name in experiment.VARIANTS
        },
        "max_calls": max_calls,
        "max_tokens": max_tokens,
    }


def read_manifest(out_dir: Path) -> dict[str, Any] | None:
    """The stored identity, or ``None`` for a new directory."""
    path = out_dir / MANIFEST_NAME
    if not path.exists():
        if (out_dir / RECORDS_NAME).exists():
            raise RunRefused("records exist without a manifest")
        return None
    try:
        identity = _strict_json(path.read_bytes().decode("utf-8"))["identity"]
        if not isinstance(identity, dict) or not isinstance(identity["provider"], dict):
            raise TypeError("identity")
    except (OSError, ValueError, TypeError, KeyError, RecursionError):
        raise RunRefused(f"{MANIFEST_NAME} is damaged; nothing was changed") from None
    return identity


def check_identity(
    stored: Mapping[str, Any] | None, identity: Mapping[str, Any]
) -> None:
    """Compare the fields given in ``identity`` with the stored ones."""
    if stored is None:
        return
    changed = sorted(key for key in identity if stored.get(key) != identity[key])
    if changed:
        raise RunRefused(
            "this directory belongs to a different run; changed: " + ", ".join(changed)
        )


def write_manifest(out_dir: Path, identity: Mapping[str, Any]) -> None:
    _write(
        out_dir / MANIFEST_NAME,
        json.dumps({"created": _now(), "identity": identity}, indent=2),
    )


# ---------- command line ----------

# Returns the provider and the facts that identify it. Never returns or records the key.
ProviderFactory = Callable[[], tuple[ChatProvider, Mapping[str, Any]]]


def live_provider() -> tuple[ChatProvider, Mapping[str, Any]]:
    """The production Groq adapter, behind the chat settings and the tracing guard."""
    # Imported here so that a dry run never builds chat settings or loads the SDK.
    from app.core.chat_readiness import get_ready_chat_settings
    from app.rag import chat_provider_groq as groq_adapter

    settings = get_ready_chat_settings()
    return groq_adapter.GroqChatProvider(settings), {
        "model": settings.model,
        "temperature": groq_adapter.TEMPERATURE,
        "reasoning_effort": groq_adapter.REASONING_EFFORT,
    }


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="CP5 V1 vs V3 experiment")
    parser.add_argument("--execute-live", action="store_true", help="make paid calls")
    parser.add_argument("--pilot", action="store_true", help="12 cases, 1 repeat")
    parser.add_argument("--out-dir", type=Path)
    parser.add_argument("--max-calls", type=int)
    parser.add_argument("--max-tokens", type=int)
    parser.add_argument(
        "--daily-budget", type=int, help="tokens this directory may reserve in 24 hours"
    )
    parser.add_argument("--tpm-limit", type=int, default=pacing.DEFAULT_TPM_LIMIT)
    return parser


def _check_pacing(args: argparse.Namespace) -> None:
    if not 1 <= args.tpm_limit <= pacing.PUBLISHED_TPM:
        raise RunRefused(f"--tpm-limit must be from 1 to {pacing.PUBLISHED_TPM}")
    if args.daily_budget is not None and args.daily_budget < 1:
        raise RunRefused("--daily-budget must be positive")


def _check_limits(args: argparse.Namespace) -> None:
    if args.daily_budget is None:
        raise RunRefused("--execute-live needs --daily-budget")
    if args.out_dir is None or args.max_calls is None or args.max_tokens is None:
        raise RunRefused("--execute-live needs --out-dir, --max-calls and --max-tokens")
    if not 1 <= args.max_calls <= HARD_MAX_CALLS:
        raise RunRefused(f"--max-calls must be from 1 to {HARD_MAX_CALLS}")
    if not 1 <= args.max_tokens <= HARD_MAX_TOKENS:
        raise RunRefused(f"--max-tokens must be from 1 to {HARD_MAX_TOKENS}")


def main(
    argv: Sequence[str] | None = None,
    *,
    provider_factory: ProviderFactory = live_provider,
    sleep: Callable[[float], None] = time.sleep,
    clock: Callable[[], float] = time.time,
    out: Callable[[str], None] = print,
) -> int:
    args = _parser().parse_args(argv)
    try:
        cases, cases_hash = experiment.load_cases()
        if cases_hash != experiment.APPROVED_CASES_SHA256:
            raise RunRefused("the case file is not the approved one")
        repeats = REPEATS
        if args.pilot:
            cases, repeats = pilot_cases(cases), PILOT_REPEATS
        _check_pacing(args)
        if not args.execute_live:
            daily = args.daily_budget or pacing.PUBLISHED_TPD
            for line in dry_run_lines(cases, repeats, args.tpm_limit, daily):
                out(line)
            return EXIT_OK

        _check_limits(args)
        out_dir = check_out_dir(args.out_dir)
        schedule = build_schedule(cases, repeats)
        prepared = prepare_all(cases)
        with locked(out_dir):
            records = out_dir / RECORDS_NAME
            limits = {"max_calls": args.max_calls, "max_tokens": args.max_tokens}
            identity = build_identity(
                cases_hash=cases_hash, schedule=schedule, prepared=prepared, **limits
            )
            # Everything on disk is checked before a provider exists or a file changes.
            stored = read_manifest(out_dir)
            check_identity(stored, identity)
            preflight(
                records,
                schedule,
                prepared,
                tpm_limit=args.tpm_limit,
                clock=clock,
                **limits,
            )
            try:
                provider, facts = provider_factory()
            except Exception as exc:  # noqa: BLE001 - never echo settings or the key
                raise RunRefused(
                    f"provider is not ready: {type(exc).__name__}"
                ) from None
            try:
                identity["provider"] = dict(facts)
                check_identity(stored, identity)
                if stored is None:
                    write_manifest(out_dir, identity)
                try:
                    reason = run_calls(
                        schedule,
                        prepared,
                        provider,
                        records,
                        daily_budget=args.daily_budget,
                        tpm_limit=args.tpm_limit,
                        sleep=sleep,
                        clock=clock,
                        **limits,
                    )
                except RunRefused:
                    raise
                except Exception as exc:  # noqa: BLE001 - report the class name only
                    reason = f"error: {type(exc).__name__}"
            finally:
                close = getattr(provider, "close", None)
                if close is not None:
                    close()
            state = load_journal(records, schedule, prepared, **limits)
            events = read_events(records)
            now = pacing.now_ms(clock)
            counted = pacing.used(pacing.ledger_of(events), now, pacing.DAY_MS)
            retry_after = events[-1].get("retry_after_ms") if events else None
            rows = score_rows(schedule, prepared, state)
            _write(
                out_dir / SCORES_NAME, "".join(json.dumps(row) + "\n" for row in rows)
            )
            summary = {
                "stop_reason": reason,
                "scoring_code_sha256": scoring_code_sha256(),
                "planned_calls": len(schedule),
                "calls_made": state.calls,
                "tokens_counted": state.tokens,
                "calls_not_started": sum(c.key not in state.started for c in schedule),
                "pacing": {
                    "tpm_limit": args.tpm_limit,
                    "daily_budget": args.daily_budget,
                    "reserved_last_24h": counted,
                    "retry_after_ms": retry_after,
                },
                **experiment.summarize(rows),
            }
            _write(out_dir / SUMMARY_NAME, json.dumps(summary, indent=2))
    except (RunRefused, experiment.ExperimentError) as exc:
        out(f"refused: {exc}")
        return EXIT_REFUSED
    out(
        f"stopped: {reason}; calls made: {state.calls}; tokens counted: {state.tokens}; "
        f"not started: {summary['calls_not_started']}"
    )
    out(f"reserved in the last 24 hours: {counted} of {args.daily_budget}")
    if reason in ("rate_limited", "retry_after_pending"):
        if retry_after is None:
            out(
                "retry-after: unknown (missing, invalid, or over the adapter's 15 s "
                "limit); check the provider's Limits page before resuming"
            )
        else:
            out(f"retry-after: {retry_after / 1000} s; resume after that")
    return EXIT_OK if reason == "completed" else EXIT_STOPPED
