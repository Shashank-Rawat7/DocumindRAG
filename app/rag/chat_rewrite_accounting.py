"""Settlement of the one question-rewrite attempt (R5.2).

Turns the outcome of a rewrite provider call into the attempt transition that records its
charge. Nothing here calls a provider, builds a prompt, reads or stores rewritten text, or
touches the request: whatever the outcome, generation may still run with the original
question. Reservation is ``chat_attempt_start.start_rewrite_attempt``; the start marker is
``chat_attempt_lifecycle.mark_llm_started``.

Contract for the caller (not integrated yet):
    1. reserve; continue only on STARTED;
    2. ``mark_llm_started``; call the provider only on APPLIED, exactly once, without
       retries and with no database transaction open;
    3. ``settle_rewrite`` with the result, or ``settle_rewrite_raised`` if the call raised;
    4. use the rewritten text only if settlement returned APPLIED. Otherwise discard it. An
       attempt left running blocks generation until ``expire_stale_attempt`` settles it
       after its lease expires.
A rewrite is never retried, including after a 429.

Every transition is fenced (running attempt, live lease, started), so a stale response
cannot change an attempt that recovery or another worker already settled.
"""

from __future__ import annotations

from sqlalchemy import select
from sqlalchemy.orm import Session

from app.models.chat_request_attempt import ChatRequestAttempt
from app.rag import chat_error_codes as codes
from app.rag.chat_attempt_lifecycle import (
    AttemptLifecycleArgumentError,
    TransitionOutcome,
    fail_with_usage,
    mark_rate_limited,
    mark_uncertain,
    settle_rewrite_rejected,
    settle_rewrite_succeeded,
)
from app.rag.chat_provider import ProviderResult, SettlementAction, settlement_action

__all__ = ["settle_rewrite", "settle_rewrite_raised"]


def _refusal(db: Session, attempt_id: int) -> TransitionOutcome | None:
    """None if the attempt is a rewrite; otherwise why nothing may be settled.

    Several transitions used below apply to either purpose, so this stops a generation
    attempt id from being settled here. ``purpose`` is written once at insert and never
    updated, so reading it before the fenced UPDATE cannot race.
    """
    if type(attempt_id) is not int or attempt_id < 1:
        raise AttemptLifecycleArgumentError("attempt_id must be a positive integer")
    with db.begin():
        purpose = db.execute(
            select(ChatRequestAttempt.purpose).where(
                ChatRequestAttempt.id == attempt_id
            )
        ).scalar_one_or_none()
    if purpose is None:
        return TransitionOutcome.NOT_FOUND
    if purpose != "rewrite":
        return TransitionOutcome.WRONG_PHASE
    return None


def settle_rewrite(
    db: Session, attempt_id: int, result: ProviderResult
) -> TransitionOutcome:
    """Settle a started rewrite attempt according to what the provider call returned.

    completed                    succeeded           usage, else the reservation
    unusable with usage          failed_with_usage   usage
    unusable without usage       uncertain           the reservation
    uncertain (timeout, ...)     uncertain           the reservation
    rate_limited                 rate_limited        0 (retry-after is ignored)
    rejected                     rejected            0
    """
    action = settlement_action(result)  # TypeError unless result is a ProviderResult
    refusal = _refusal(db, attempt_id)
    if refusal is not None:
        return refusal
    usage = result.usage
    if action is SettlementAction.PUBLISH:  # nothing is published for a rewrite
        return settle_rewrite_succeeded(
            db,
            attempt_id,
            usage.prompt_tokens if usage is not None else None,
            usage.completion_tokens if usage is not None else None,
        )
    if action is SettlementAction.FAIL_WITH_USAGE:
        return fail_with_usage(
            db,
            attempt_id,
            result.error_code,
            usage.prompt_tokens,
            usage.completion_tokens,
        )
    if action is SettlementAction.MARK_RATE_LIMITED:
        return mark_rate_limited(db, attempt_id, result.error_code)
    if action is SettlementAction.MARK_REJECTED:
        return settle_rewrite_rejected(db, attempt_id, result.error_code)
    return mark_uncertain(db, attempt_id, result.error_code)


def settle_rewrite_raised(db: Session, attempt_id: int) -> TransitionOutcome:
    """The provider call raised: it may have been billed, so the reservation is kept."""
    refusal = _refusal(db, attempt_id)
    if refusal is not None:
        return refusal
    return mark_uncertain(db, attempt_id, codes.INTERNAL_ERROR)
