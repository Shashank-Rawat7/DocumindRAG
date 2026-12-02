"""Atomic quota reservation and attempt start (Component 12 / C8.3; rewrite admission R5.2).

``start_attempt`` reserves ``reserved_tokens`` against the owner's daily quota and, in the
same transaction, creates the next ``running`` attempt for an ``in_progress`` request. It
does not know a daily limit, a reservation formula or a lease duration: the caller passes
``daily_limit_tokens``, ``reserved_tokens`` and ``lease_seconds`` and none has a default.

Atomicity. The transaction first locks the owner's ``users`` row (``SELECT ... FOR UPDATE``),
so reservations of one owner are checked and inserted one after another; another owner is
never blocked. Under READ COMMITTED the usage query that follows sees every reservation
committed before the lock was granted. The request row is locked next, which also keeps two
starts for one request apart.

Quota check (approved decisions):
    used = settled charges of attempts started in the current UTC day
         + reserved_tokens of running attempts started in the current UTC day
         + reserved_tokens of running attempts that have NOT started (llm_started_at NULL)
           and whose lease is still live
    allowed  <=>  used + reserved_tokens <= daily_limit_tokens
The current UTC day comes from the database clock. An unstarted running attempt with an
expired lease is not counted: llm_started_at is committed before the provider call, so it
provably issued none. Once llm_started_at is set, ordinary UTC-day accounting applies and
there is no re-check at that point. This differs on purpose from ``get_daily_usage``
(C8.2), which stays the historical definition and excludes unstarted attempts; its code is
not touched or called here (it would open a second transaction).

Outcomes (nothing is written for any outcome except STARTED):
    STARTED                the attempt row was inserted (status running, llm_started_at NULL)
    QUOTA_EXCEEDED         the reservation does not fit; the request stays in_progress
    REQUEST_NOT_FOUND      no such request for this owner (missing or someone else's)
    REQUEST_NOT_IN_PROGRESS  the request already succeeded or failed
    ATTEMPT_ALREADY_RUNNING  a running attempt exists (live or expired): no takeover here
    GENERATION_ALREADY_ATTEMPTED  the request already has a succeeded, failed_with_usage,
                           uncertain or rejected generation attempt (the 429 retry is
                           unaffected)
    RETRY_LIMIT_REACHED    the request already has two rate_limited generation attempts
                           (one 429 retry)
    REQUEST_CEILING_EXCEEDED  the request has a rewrite attempt and its reservation plus
                           this one exceeds PER_REQUEST_TOKEN_CEILING

Purposes (R5.2). ``start_attempt`` creates generation attempts. The paid-attempt guard and the
429 cap count generation attempts only, so a rewrite attempt in any settled status neither
blocks generation nor uses its retry. The running check and daily usage cover both purposes.
Attempt numbers are shared: after a rewrite (1), generation is 2 and its 429 retry is 3.
When a rewrite attempt exists, ``rewrite reserved_tokens + this reserved_tokens`` must not
exceed PER_REQUEST_TOKEN_CEILING. Earlier generation attempts are not added. The rewrite's
reservation counts whatever its status or charge. This limits reservations, not billed
tokens. Without a rewrite attempt no per-request ceiling is applied here.

``start_rewrite_attempt`` reserves the one rewrite attempt of a request, under the same user
and request locks. It requires an in-progress request with NO attempt of any kind (so a
rewrite is never retried, whatever became of it), a reservation of at most
MAX_REWRITE_RESERVATION, and daily room for this reservation plus MAX_REQUEST_RESERVATION.
That generation headroom is checked, not held: other requests may consume it later. No
outcome of either function changes the request.

Admission guard (C9.5a). No second non-429 generation attempt is admitted for a request; the
explicitly permitted 429 retry remains available. Once an attempt ended ``succeeded``,
``failed_with_usage``, ``uncertain`` or ``rejected`` (the statuses whose ``llm_started_at`` is
set and that are not a 429), ``GENERATION_ALREADY_ATTEMPTED`` is returned and nothing is written.
``failed_before_call`` and ``abandoned`` (provably never started) and ``rate_limited`` (the one
approved retry) do not count. The guard is its own read-only statement, issued right after the
running-attempt check and under the request lock, before the 429 cap and the quota check, so a
request that already has such an attempt never reports quota or retry-limit outcomes instead.
Why it is exact under READ COMMITTED: attempts are created only here, under the request lock;
an attempt can enter one of these statuses only from ``running`` (worker settlement and expiry
alike, neither of which takes the request lock); so once the running check has found nothing,
no attempt can become one afterwards, and any that already did committed before the running
check, so the next statement sees it. The two checks must stay separate statements in this
order; tests pin the order and the isolation level.

Not done here: stamping llm_started_at, finishing or abandoning an attempt, reaping and any
request state change (see chat_attempt_lifecycle). The 429 retry cap counts only
rate_limited attempts: the first 429 allows one retry, a second ends retries.
The lease is returned to the database as ``clock_timestamp() + lease_seconds``.

Like every service in app/rag, the function is one transaction opened with
``with db.begin():``; the session must have no transaction in progress.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import timedelta
from enum import Enum

from sqlalchemy import case, func, insert, select, text
from sqlalchemy.orm import Session

from app.core.chat_config import (
    MAX_REQUEST_RESERVATION,
    MAX_REWRITE_RESERVATION,
    PER_REQUEST_TOKEN_CEILING,
)
from app.models.chat_request import ChatRequest
from app.models.chat_request_attempt import ChatRequestAttempt
from app.rag.chat_idempotency import ChatIdempotencyError
from app.rag.chat_quota_usage import UTC, utc_day_bounds

__all__ = [
    "AttemptStartArgumentError",
    "AttemptStartOutcome",
    "AttemptStartResult",
    "RewriteStartOutcome",
    "RewriteStartResult",
    "start_attempt",
    "start_rewrite_attempt",
]

_INT32_MAX = 2_147_483_647  # reserved_tokens is a 32-bit INTEGER column
_MAX_RATE_LIMITED_ATTEMPTS = (
    2  # one 429 retry: a second rate_limited attempt ends retries
)


# Terminal statuses of an attempt that was started (llm_started_at is set, enforced by
# ck_chat_request_attempts_llm_started_consistent) and is not the approved 429 retry. 'rejected'
# is included although it charges nothing: the provider answered, so it is not retried either.
# 'running' is handled by its own check; 'rate_limited' never counts.
_NON_RETRYABLE_STARTED_STATUSES = (
    "succeeded",
    "failed_with_usage",
    "uncertain",
    "rejected",
)


class AttemptStartArgumentError(ChatIdempotencyError):
    """An argument has an invalid type or value."""


class AttemptStartOutcome(str, Enum):
    STARTED = "started"
    QUOTA_EXCEEDED = "quota_exceeded"
    REQUEST_NOT_FOUND = "request_not_found"
    REQUEST_NOT_IN_PROGRESS = "request_not_in_progress"
    ATTEMPT_ALREADY_RUNNING = "attempt_already_running"
    GENERATION_ALREADY_ATTEMPTED = "generation_already_attempted"
    RETRY_LIMIT_REACHED = "retry_limit_reached"
    REQUEST_CEILING_EXCEEDED = "request_ceiling_exceeded"


@dataclass(frozen=True, slots=True)
class AttemptStartResult:
    outcome: AttemptStartOutcome
    attempt_id: int | None = None  # STARTED only
    attempt_number: int | None = None  # STARTED only
    used_tokens: int | None = (
        None  # STARTED and QUOTA_EXCEEDED: usage before this reservation
    )


class RewriteStartOutcome(str, Enum):
    STARTED = "started"
    QUOTA_EXCEEDED = "quota_exceeded"
    REQUEST_NOT_FOUND = "request_not_found"
    REQUEST_NOT_IN_PROGRESS = "request_not_in_progress"
    ATTEMPT_ALREADY_RUNNING = "attempt_already_running"
    REWRITE_ALREADY_ATTEMPTED = "rewrite_already_attempted"
    GENERATION_ALREADY_PRESENT = "generation_already_present"
    REQUEST_CEILING_EXCEEDED = "request_ceiling_exceeded"


@dataclass(frozen=True, slots=True)
class RewriteStartResult:
    outcome: RewriteStartOutcome
    attempt_id: int | None = None  # STARTED only
    attempt_number: int | None = None  # STARTED only
    used_tokens: int | None = (
        None  # STARTED and QUOTA_EXCEEDED: usage before this reservation
    )


def _check_int(
    name: str, value: object, minimum: int, maximum: int | None = None
) -> None:
    if (
        type(value) is not int
        or value < minimum
        or (maximum is not None and value > maximum)
    ):
        raise AttemptStartArgumentError(
            f"{name} must be an integer of at least {minimum}"
        )


def _lock_owner_and_request(db: Session, owner_id: int, request_id: int):
    """Lock the owner row, then the request row, and return the request status.

    Must run inside the caller's transaction. None means there is no such owner, or no such
    request of this owner.
    """
    # 1. Serialize this owner's reservations. No such user means no such request.
    # (Plain SQL: the User ORM class would drag every model it relates to into mapper
    # configuration.)
    locked_owner = db.execute(
        text("SELECT id FROM users WHERE id = :owner_id FOR UPDATE"),
        {"owner_id": owner_id},
    ).scalar_one_or_none()
    if locked_owner is None:
        return None
    # 2. The request must be this owner's; its status is returned under the row lock.
    return db.execute(
        select(ChatRequest.status)
        .where(ChatRequest.id == request_id, ChatRequest.owner_id == owner_id)
        .with_for_update()
    ).scalar_one_or_none()


def _daily_usage_for_admission(db: Session, owner_id: int) -> int:
    """Usage for the current UTC day (database clock), including live unstarted holds.

    Covers attempts of both purposes. Must run inside the caller's transaction, after the
    owner row is locked.
    """
    attempt = ChatRequestAttempt
    now = db.execute(select(func.clock_timestamp())).scalar_one()
    day_start, day_end = utc_day_bounds(now.astimezone(UTC).date())
    in_day = (attempt.llm_started_at >= day_start) & (attempt.llm_started_at < day_end)
    is_running = attempt.status == "running"
    live_unstarted = (
        is_running
        & attempt.llm_started_at.is_(None)
        & (attempt.lease_expires_at > func.clock_timestamp())
    )
    return int(
        db.execute(
            select(
                func.coalesce(
                    func.sum(
                        case(
                            (~is_running & in_day, attempt.charged_tokens),
                            (is_running & in_day, attempt.reserved_tokens),
                            (live_unstarted, attempt.reserved_tokens),
                            else_=0,
                        )
                    ),
                    0,
                )
            )
            .select_from(attempt)
            .join(ChatRequest, ChatRequest.id == attempt.request_id)
            .where(ChatRequest.owner_id == owner_id)
        ).scalar_one()
    )


def _insert_running_attempt(
    db: Session,
    request_id: int,
    attempt_number: int,
    purpose: str,
    reserved_tokens: int,
    lease_seconds: int,
) -> int:
    """Insert one running, not-yet-started attempt and return its id."""
    attempt = ChatRequestAttempt
    return db.execute(
        insert(attempt)
        .values(
            request_id=request_id,
            attempt_number=attempt_number,
            purpose=purpose,
            status="running",
            lease_expires_at=func.clock_timestamp() + timedelta(seconds=lease_seconds),
            reserved_tokens=reserved_tokens,
        )
        .returning(attempt.id)
    ).scalar_one()


def start_attempt(
    db: Session,
    owner_id: int,
    request_id: int,
    *,
    reserved_tokens: int,
    daily_limit_tokens: int,
    lease_seconds: int,
) -> AttemptStartResult:
    _check_int("owner_id", owner_id, 1)
    _check_int("request_id", request_id, 1)
    _check_int("reserved_tokens", reserved_tokens, 1, _INT32_MAX)
    _check_int("daily_limit_tokens", daily_limit_tokens, 1)
    _check_int("lease_seconds", lease_seconds, 1)

    attempt = ChatRequestAttempt
    with db.begin():
        # 1-2. Owner lock, then the request, which must be this owner's and in progress.
        request_status = _lock_owner_and_request(db, owner_id, request_id)
        if request_status is None:
            return AttemptStartResult(AttemptStartOutcome.REQUEST_NOT_FOUND)
        if request_status != "in_progress":
            return AttemptStartResult(AttemptStartOutcome.REQUEST_NOT_IN_PROGRESS)

        # 3. One running attempt per request; an expired one is not taken over here.
        has_running = db.execute(
            select(attempt.id)
            .where(attempt.request_id == request_id, attempt.status == "running")
            .limit(1)
        ).first()
        if has_running is not None:
            return AttemptStartResult(AttemptStartOutcome.ATTEMPT_ALREADY_RUNNING)

        # 3a. No second provider attempt: a separate statement, after the running check above
        # and under the same request lock (see "Admission guard" in the module docstring).
        has_generated = db.execute(
            select(attempt.id)
            .where(
                attempt.request_id == request_id,
                attempt.purpose == "generation",
                attempt.status.in_(_NON_RETRYABLE_STARTED_STATUSES),
            )
            .limit(1)
        ).first()
        if has_generated is not None:
            return AttemptStartResult(AttemptStartOutcome.GENERATION_ALREADY_ATTEMPTED)

        # 3b. At most one retry after a 429 (counted under the request lock held above).
        rate_limited = db.execute(
            select(func.count())
            .select_from(attempt)
            .where(
                attempt.request_id == request_id,
                attempt.purpose == "generation",
                attempt.status == "rate_limited",
            )
        ).scalar_one()
        if rate_limited >= _MAX_RATE_LIMITED_ATTEMPTS:
            return AttemptStartResult(AttemptStartOutcome.RETRY_LIMIT_REACHED)

        # 3c. A rewrite reservation and this one share the per-request ceiling. Only the
        # rewrite row is added: an earlier 429'd generation attempt is not.
        rewrite_reserved = db.execute(
            select(attempt.reserved_tokens).where(
                attempt.request_id == request_id, attempt.purpose == "rewrite"
            )
        ).scalar_one_or_none()
        if (
            rewrite_reserved is not None
            and rewrite_reserved + reserved_tokens > PER_REQUEST_TOKEN_CEILING
        ):
            return AttemptStartResult(AttemptStartOutcome.REQUEST_CEILING_EXCEEDED)

        # 4. Usage for the current UTC day (database clock), including live unstarted holds.
        used = _daily_usage_for_admission(db, owner_id)
        if used + reserved_tokens > daily_limit_tokens:
            return AttemptStartResult(
                AttemptStartOutcome.QUOTA_EXCEEDED, used_tokens=used
            )

        # 5. Reserve: insert the next running attempt (llm_started_at stays NULL).
        attempt_number = db.execute(
            select(func.coalesce(func.max(attempt.attempt_number), 0) + 1).where(
                attempt.request_id == request_id
            )
        ).scalar_one()
        attempt_id = _insert_running_attempt(
            db,
            request_id,
            attempt_number,
            "generation",
            reserved_tokens,
            lease_seconds,
        )
        return AttemptStartResult(
            AttemptStartOutcome.STARTED,
            attempt_id=attempt_id,
            attempt_number=attempt_number,
            used_tokens=used,
        )


def start_rewrite_attempt(
    db: Session,
    owner_id: int,
    request_id: int,
    *,
    reserved_tokens: int,
    daily_limit_tokens: int,
    lease_seconds: int,
) -> RewriteStartResult:
    """Reserve the one rewrite attempt of a request (see "Purposes" in the module docstring)."""
    _check_int("owner_id", owner_id, 1)
    _check_int("request_id", request_id, 1)
    _check_int("reserved_tokens", reserved_tokens, 1, _INT32_MAX)
    _check_int("daily_limit_tokens", daily_limit_tokens, 1)
    _check_int("lease_seconds", lease_seconds, 1)

    attempt = ChatRequestAttempt
    with db.begin():
        request_status = _lock_owner_and_request(db, owner_id, request_id)
        if request_status is None:
            return RewriteStartResult(RewriteStartOutcome.REQUEST_NOT_FOUND)
        if request_status != "in_progress":
            return RewriteStartResult(RewriteStartOutcome.REQUEST_NOT_IN_PROGRESS)

        # Any existing attempt refuses the rewrite. Attempts are created only under the
        # request lock held here, so "none" cannot change before the insert.
        existing = db.execute(
            select(attempt.purpose, attempt.status).where(
                attempt.request_id == request_id
            )
        ).all()
        if any(row.status == "running" for row in existing):
            return RewriteStartResult(RewriteStartOutcome.ATTEMPT_ALREADY_RUNNING)
        if any(row.purpose == "rewrite" for row in existing):
            return RewriteStartResult(RewriteStartOutcome.REWRITE_ALREADY_ATTEMPTED)
        if existing:
            return RewriteStartResult(RewriteStartOutcome.GENERATION_ALREADY_PRESENT)

        if reserved_tokens > MAX_REWRITE_RESERVATION:
            return RewriteStartResult(RewriteStartOutcome.REQUEST_CEILING_EXCEEDED)

        # Daily room for the rewrite AND the largest generation that may follow it.
        used = _daily_usage_for_admission(db, owner_id)
        if used + reserved_tokens + MAX_REQUEST_RESERVATION > daily_limit_tokens:
            return RewriteStartResult(
                RewriteStartOutcome.QUOTA_EXCEEDED, used_tokens=used
            )

        # The request has no attempt, so the rewrite is attempt 1.
        attempt_id = _insert_running_attempt(
            db, request_id, 1, "rewrite", reserved_tokens, lease_seconds
        )
        return RewriteStartResult(
            RewriteStartOutcome.STARTED,
            attempt_id=attempt_id,
            attempt_number=1,
            used_tokens=used,
        )
