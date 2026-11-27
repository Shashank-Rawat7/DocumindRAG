"""C11 execution safety controls: the run token budget, the inter-question pacing and the circuit breaker.

Everything here is a pure function of the journal (``rag_capture.JournalState``). Nothing is stored apart from the
journal, so a resumed run rebuilds exactly the same budget state and failure streak by replaying it.

Run token budget (``C11_RUN_TOKEN_BUDGET`` = provider-call cap x maximum per-call reservation = 48 x 4,524)
    A call reserves what the pipeline reserves in the database: ``estimate_prompt_tokens(system, user)`` plus
    ``MAX_COMPLETION_TOKENS``; the wrapper journals that number in ``call_started``. A call is charged as the
    database settlement charges it (``chat_attempt_lifecycle``):

        completed / unusable with usage       prompt + completion tokens (even above the reservation: nothing clamps)
        completed / unusable without usage    the reservation
        uncertain, or an exception raised     the reservation
        rate limited, rejected                0
        started but never finished (dangling) the reservation, until it is shown otherwise (never)

    ``spent = settled + active reservations + dangling reservations``. A call is admitted only if
    ``spent + its reservation <= budget``; a question only if its FIRST call fits at the worst case
    (``spent + MAX_REQUEST_RESERVATION <= budget``). No retry capacity is reserved in advance: a rate-limited attempt
    settles at zero, so a retry is checked by the call-level gate immediately before it is made, and refused
    (``run_budget``, charge 0) if it does not fit then. This is a conservative engineering budget, not a spending guarantee: the estimator is a heuristic and
    real usage can exceed a reservation. It sits beside, and never replaces, the provider-call cap and the daily quota.

Minimum call interval (``MIN_CALL_INTERVAL_SECONDS``)
    The provider's per-minute token limit (8,000 tokens a minute for the run's model and account) is the binding limit:
    calls of about 1,500 tokens made every 5 to 6 seconds drained it and produced rate limits. Consecutive provider
    calls, a retry included, therefore start at least this far apart. It is enforced where every call passes
    (``CapturingProvider.generate``), measured start to start, and it adds to the provider's ``retry-after`` wait rather
    than replacing it: the wait before a call is whatever of the interval has not already elapsed since the previous
    call started, and a retry's ``retry-after`` sleep counts as elapsed time. It never delays a call that is refused.

Circuit breaker
    A question's final provider result is a failure when its last finished call did not complete. A rate limit
    followed by a successful retry is a success (only the last call counts); a question that made no provider call
    changes nothing. The breaker trips at ``CIRCUIT_BREAKER_THRESHOLD`` consecutive failures.
"""
from __future__ import annotations

from dataclasses import dataclass

from app.core.chat_config import MAX_COMPLETION_TOKENS, MAX_REQUEST_RESERVATION
from app.rag.chat_prompt import estimate_prompt_tokens
from app.rag.evaluation.rag_capture import (
    PROVIDER_CALL_CAP,
    InvocationState,
    JournalState,
    QuestionState,
)

C11_RUN_TOKEN_BUDGET = 217_152
PACING_SECONDS = 5.0
MIN_CALL_INTERVAL_SECONDS = 14.0  # call start to call start, retries included (the 8,000 tokens/minute limit at ~1,500/call)
CIRCUIT_BREAKER_THRESHOLD = 3

STOP_CAPACITY = "capacity"
STOP_BUDGET = "budget"
STOP_CIRCUIT_BREAKER = "circuit_breaker"
STOP_IDENTITY = "identity_unverified"  # the runtime code identity differs from the preflight, or cannot be verified

_FAILURE_KINDS_WITH_USAGE = frozenset({"completed", "unusable"})
_ZERO_CHARGE_KINDS = frozenset({"rate_limited", "rejected"})


# ------------------------------------------------------------------------------------------------ budget
def settled_charge(result_kind: str | None, prompt_tokens: int | None, completion_tokens: int | None,
                   reserved: int) -> int:
    """What the database settlement charges a finished call (see the module docstring)."""
    if result_kind in _ZERO_CHARGE_KINDS:
        return 0
    if result_kind in _FAILURE_KINDS_WITH_USAGE and prompt_tokens is not None and completion_tokens is not None:
        return prompt_tokens + completion_tokens  # may exceed the reservation: nothing clamps it
    return reserved  # no usage reported, uncertain, or an exception inside the call


@dataclass(frozen=True, slots=True)
class BudgetState:
    settled: int  # charges of finished calls
    active_reserved: int  # reservation of a call in flight now
    dangling_reserved: int  # reservation of a call that started and never finished (a crash)
    calls_without_reservation: int  # journaled before the gate existed: charged MAX_REQUEST_RESERVATION

    @property
    def spent(self) -> int:
        return self.settled + self.active_reserved + self.dangling_reserved


def _in_flight(q: QuestionState, inv: InvocationState) -> bool:
    return (q.pending == inv.index and not q.finished and q.interruptions == 0 and not q.error_pending
            and inv.index not in q.abandoned)


def compute_budget_state(state: JournalState) -> BudgetState:
    settled = active = dangling = unreserved = 0
    for q in state.questions.values():
        for inv in q.invocations.values():
            if inv.kind != "call":
                continue
            reserved = inv.reserved_tokens
            if reserved is None:
                reserved, unreserved = MAX_REQUEST_RESERVATION, unreserved + 1  # conservative: the worst case
            if inv.finished:
                settled += settled_charge(inv.result_kind, inv.prompt_tokens, inv.completion_tokens, reserved)
            elif _in_flight(q, inv):
                active += reserved
            else:
                dangling += reserved
    return BudgetState(settled, active, dangling, unreserved)


class RunTokenBudget:
    """The ``rag_capture.BudgetGate`` of the run."""

    def __init__(self, budget: int = C11_RUN_TOKEN_BUDGET) -> None:
        if type(budget) is not int or budget < MAX_REQUEST_RESERVATION:
            raise ValueError("the budget must be an int that holds at least one maximum reservation")
        self.budget = budget

    def reserve_for(self, system_message: str, user_message: str) -> int:
        return estimate_prompt_tokens(system_message, user_message) + MAX_COMPLETION_TOKENS

    def spent(self, state: JournalState) -> int:
        return compute_budget_state(state).spent

    def remaining(self, state: JournalState) -> int:
        return self.budget - self.spent(state)

    def admits(self, state: JournalState, reserved: int) -> bool:
        return self.spent(state) + reserved <= self.budget

    def admits_question(self, state: JournalState, calls_still_possible: int) -> bool:
        """Only the first call is checked (at the worst-case reservation); retries are never reserved in advance."""
        return calls_still_possible < 1 or self.spent(state) + MAX_REQUEST_RESERVATION <= self.budget


# ----------------------------------------------------------------------------------------------- breaker
def consecutive_final_failures(state: JournalState) -> int:
    """The failure streak at the end of the finished questions, in the order they finished."""
    streak = 0
    for q in sorted((q for q in state.questions.values() if q.finished), key=lambda q: q.finished_at_seq or 0):
        finished_calls = [i for i in q.invocations.values() if i.kind == "call" and i.finished]
        if not finished_calls:
            continue  # no provider call (failed before one, or answered from a replay): neither success nor failure
        last = max(finished_calls, key=lambda i: i.index)
        streak = 0 if last.result_kind == "completed" else streak + 1
    return streak


def breaker_tripped(state: JournalState, threshold: int | None) -> bool:
    return threshold is not None and consecutive_final_failures(state) >= threshold


def early_stop(stop_reason: str, not_run: int = 0) -> bool:
    """The value of ``RunIntegrity.early_stop`` for a driver stop reason: anything but a full completion."""
    return stop_reason != "completed" or not_run > 0


__all__ = ["STOP_IDENTITY", "early_stop", "C11_RUN_TOKEN_BUDGET", "CIRCUIT_BREAKER_THRESHOLD", "MIN_CALL_INTERVAL_SECONDS", "PACING_SECONDS", "PROVIDER_CALL_CAP", "BudgetState",
           "RunTokenBudget", "breaker_tripped", "compute_budget_state", "consecutive_final_failures", "settled_charge"]
