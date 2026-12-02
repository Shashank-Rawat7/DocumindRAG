"""One question's contextualization, with its accounting (R5.3.4 Stage B).

In the application only ``app/api/chat_deps.py`` imports this module: lazily, and only when
contextualization is enabled, which this build does not allow. ``ContextualizationStep`` joins the
existing parts in the approved order: read the request, read this conversation's recent
history, plan the rewrite, reserve it, mark the call started, call the provider once with
no transaction open, settle it, and say what the caller must do next.

The answer is a ``ContextDecision``
-----------------------------------
``USE_REWRITE``   go on with the rewritten question.
``USE_ORIGINAL``  go on with the question exactly as it was given.
``STOP``          do not go on. There is no query; ``stop_kind`` says why.

A decision to go on is made only when no rewrite attempt of this request is left running by
this call: either none was reserved, or it was settled with ``APPLIED``. Everything that
cannot be established stops the request. The step never fails, finalizes or edits the
request; what a ``STOP`` means for it is the caller's job.

Exceptions
----------
``Exception`` raised by a dependency becomes a decision, with two exceptions that
propagate: a failed rollback, and a failing ``db.in_transaction()``. ``BaseException``
(cancellation, interpreter exit) is never caught; an attempt that was already started then
stays running until its lease expires. Decisions and rollbacks are made after the
``except`` block has ended, so a propagating error does not chain the earlier one.

Logging
-------
One line per decision: the request id and the ``ContextStatus`` name when a rewrite result
or planning fallback exists, otherwise the ``ContextReason`` name. No other value.

Limits
------
A ``ContextDecision`` proves its fields are consistent. It does not prove that a settlement
happened, ``object.__setattr__`` can bypass its checks, and ``dataclasses.asdict`` exposes
its texts.
"""

import logging
from dataclasses import dataclass, field
from enum import Enum
from typing import Final

from sqlalchemy.exc import SQLAlchemyError
from sqlalchemy.orm import Session

from app.core import chat_config
from app.rag import chat_error_codes as codes
from app.rag.chat_attempt_lifecycle import (
    TransitionOutcome,
    fail_before_call,
    mark_llm_started,
)
from app.rag.chat_attempt_start import (
    RewriteStartOutcome,
    RewriteStartResult,
    start_rewrite_attempt,
)
from app.rag.chat_contextualize import (
    MAX_REWRITE_COMPLETION_TOKENS,
    ContextStatus,
    Contextualization,
    RewritePlan,
    RewriteProvider,
    interpret_rewrite,
    plan_rewrite,
    select_previous_questions,
)
from app.rag.chat_history import HistoryError, HistoryTurn, load_recent_turns
from app.rag.chat_provider import ProviderResult
from app.rag.chat_request_finalization import RequestResult, get_request_result
from app.rag.chat_rewrite_accounting import settle_rewrite, settle_rewrite_raised

__all__ = [
    "ContextAction",
    "ContextDecision",
    "ContextReason",
    "ContextualizationStep",
    "StopKind",
]

logger = logging.getLogger(__name__)


class ContextAction(Enum):
    USE_ORIGINAL = "use_original"
    USE_REWRITE = "use_rewrite"
    STOP = "stop"


class StopKind(Enum):
    """Why the request must not go on. Not a pipeline outcome."""

    NOT_FOUND = "not_found"
    FINALIZED = "finalized"  # the caller must run recovery again
    RUNNING_ELSEWHERE = "running_elsewhere"
    HALTED = "halted"  # it cannot be established that going on is safe


class ContextReason(Enum):
    """The single cause of a decision. Each one fixes its action and stop kind."""

    # USE_REWRITE
    REWRITE_ACCEPTED = "rewrite_accepted"
    # USE_ORIGINAL: no rewrite attempt was reserved
    NO_CONVERSATION = "no_conversation"
    HISTORY_UNAVAILABLE = "history_unavailable"
    PLAN_FALLBACK = "plan_fallback"
    QUOTA_EXCEEDED = "quota_exceeded"
    REWRITE_ALREADY_ATTEMPTED = "rewrite_already_attempted"
    GENERATION_ALREADY_PRESENT = "generation_already_present"
    # USE_ORIGINAL: the reserved attempt was settled
    RELEASED_BEFORE_CALL = "released_before_call"
    PROVIDER_CALL_FAILED = "provider_call_failed"
    REWRITE_NOT_USED = "rewrite_not_used"
    INTERPRETATION_FAILED = "interpretation_failed"
    # STOP
    REQUEST_NOT_FOUND = "request_not_found"
    REQUEST_NOT_IN_PROGRESS = "request_not_in_progress"
    ATTEMPT_ALREADY_RUNNING = "attempt_already_running"
    REQUEST_LOOKUP_FAILED = "request_lookup_failed"
    REQUEST_CEILING_EXCEEDED = "request_ceiling_exceeded"
    RESERVATION_FAILED = "reservation_failed"
    RESERVATION_UNRECOGNIZED = "reservation_unrecognized"
    START_MARK_REFUSED = "start_mark_refused"
    START_MARK_FAILED = "start_mark_failed"
    TRANSACTION_OPEN = "transaction_open"
    SETTLEMENT_REFUSED = "settlement_refused"
    SETTLEMENT_FAILED = "settlement_failed"
    UNEXPECTED_ERROR = "unexpected_error"


_USE_REWRITE: Final = (ContextAction.USE_REWRITE, None)
_USE_ORIGINAL: Final = (ContextAction.USE_ORIGINAL, None)
_HALT: Final = (ContextAction.STOP, StopKind.HALTED)

# Written out one by one on purpose: a reason missing here cannot be constructed.
_REASON_RULES: Final[dict[ContextReason, tuple[ContextAction, StopKind | None]]] = {
    ContextReason.REWRITE_ACCEPTED: _USE_REWRITE,
    ContextReason.NO_CONVERSATION: _USE_ORIGINAL,
    ContextReason.HISTORY_UNAVAILABLE: _USE_ORIGINAL,
    ContextReason.PLAN_FALLBACK: _USE_ORIGINAL,
    ContextReason.QUOTA_EXCEEDED: _USE_ORIGINAL,
    ContextReason.REWRITE_ALREADY_ATTEMPTED: _USE_ORIGINAL,
    ContextReason.GENERATION_ALREADY_PRESENT: _USE_ORIGINAL,
    ContextReason.RELEASED_BEFORE_CALL: _USE_ORIGINAL,
    ContextReason.PROVIDER_CALL_FAILED: _USE_ORIGINAL,
    ContextReason.REWRITE_NOT_USED: _USE_ORIGINAL,
    ContextReason.INTERPRETATION_FAILED: _USE_ORIGINAL,
    ContextReason.REQUEST_NOT_FOUND: (ContextAction.STOP, StopKind.NOT_FOUND),
    ContextReason.REQUEST_NOT_IN_PROGRESS: (ContextAction.STOP, StopKind.FINALIZED),
    ContextReason.ATTEMPT_ALREADY_RUNNING: (
        ContextAction.STOP,
        StopKind.RUNNING_ELSEWHERE,
    ),
    ContextReason.REQUEST_LOOKUP_FAILED: _HALT,
    ContextReason.REQUEST_CEILING_EXCEEDED: _HALT,
    ContextReason.RESERVATION_FAILED: _HALT,
    ContextReason.RESERVATION_UNRECOGNIZED: _HALT,
    ContextReason.START_MARK_REFUSED: _HALT,
    ContextReason.START_MARK_FAILED: _HALT,
    ContextReason.TRANSACTION_OPEN: _HALT,
    ContextReason.SETTLEMENT_REFUSED: _HALT,
    ContextReason.SETTLEMENT_FAILED: _HALT,
    ContextReason.UNEXPECTED_ERROR: _HALT,
}

# Reservation outcomes other than STARTED. All of them wrote nothing. An outcome that is
# not listed here stops the request.
_RESERVATION_REFUSALS: Final[dict[RewriteStartOutcome, ContextReason]] = {
    RewriteStartOutcome.QUOTA_EXCEEDED: ContextReason.QUOTA_EXCEEDED,
    RewriteStartOutcome.REWRITE_ALREADY_ATTEMPTED: (
        ContextReason.REWRITE_ALREADY_ATTEMPTED
    ),
    RewriteStartOutcome.GENERATION_ALREADY_PRESENT: (
        ContextReason.GENERATION_ALREADY_PRESENT
    ),
    RewriteStartOutcome.REQUEST_CEILING_EXCEEDED: (
        ContextReason.REQUEST_CEILING_EXCEEDED
    ),
    RewriteStartOutcome.ATTEMPT_ALREADY_RUNNING: ContextReason.ATTEMPT_ALREADY_RUNNING,
    RewriteStartOutcome.REQUEST_NOT_IN_PROGRESS: ContextReason.REQUEST_NOT_IN_PROGRESS,
    RewriteStartOutcome.REQUEST_NOT_FOUND: ContextReason.REQUEST_NOT_FOUND,
}


@dataclass(frozen=True, slots=True)
class ContextDecision:
    """What the caller must do next. Text is left out of ``repr``.

    ``reason`` fixes ``action`` and ``stop_kind``; any other pairing is refused. Per action:

    ``USE_ORIGINAL``  ``original_question`` is an exact ``str``; nothing else is set.
    ``USE_REWRITE``   ``rewrite`` is a ``REWRITTEN`` ``Contextualization``; nothing else.
    ``STOP``          ``stop_kind`` is a ``StopKind``; no text is held.

    A wrong type raises ``TypeError``, a wrong combination ``ValueError``. Messages never
    contain the texts.
    """

    action: ContextAction
    reason: ContextReason
    original_question: str | None = field(default=None, repr=False)
    rewrite: Contextualization | None = field(default=None, repr=False)
    stop_kind: StopKind | None = None

    def __post_init__(self) -> None:
        # type() rather than isinstance(): subclasses could redefine behaviour.
        if type(self.action) is not ContextAction:
            raise TypeError("action must be a ContextAction")
        if type(self.reason) is not ContextReason:
            raise TypeError("reason must be a ContextReason")
        if (
            self.original_question is not None
            and type(self.original_question) is not str
        ):
            raise TypeError("original_question must be a str or None")
        if self.rewrite is not None and type(self.rewrite) is not Contextualization:
            raise TypeError("rewrite must be a Contextualization or None")
        if self.stop_kind is not None and type(self.stop_kind) is not StopKind:
            raise TypeError("stop_kind must be a StopKind or None")
        if _REASON_RULES.get(self.reason) != (self.action, self.stop_kind):
            raise ValueError("reason does not allow this action and stop kind")

        has_original = self.original_question is not None
        has_rewrite = self.rewrite is not None
        if self.action is ContextAction.USE_ORIGINAL:
            if not has_original or has_rewrite:
                raise ValueError("USE_ORIGINAL carries the original question only")
        elif self.action is ContextAction.USE_REWRITE:
            if has_original or not has_rewrite:
                raise ValueError("USE_REWRITE carries a rewrite only")
            if self.rewrite.status is not ContextStatus.REWRITTEN:
                raise ValueError("USE_REWRITE needs a REWRITTEN result")
        elif self.action is ContextAction.STOP:
            if has_original or has_rewrite:
                raise ValueError("STOP carries no text")
        else:
            raise ValueError("unknown action")

    @property
    def query(self) -> str | None:
        """The question to go on with; always None for ``STOP``."""
        if self.action is ContextAction.USE_ORIGINAL:
            return self.original_question
        if self.action is ContextAction.USE_REWRITE:
            return self.rewrite.query
        if self.action is ContextAction.STOP:
            return None
        raise ValueError("unknown action")


class ContextualizationStep:
    """Contextualize one request's question. Refuses to exist unless activated.

    Both the build's activation approval and the settings flag must be on, so this cannot
    be constructed in the current build. A call returns a decision, or raises as the module
    docstring says. It never changes the request itself.
    """

    def __init__(
        self, provider: RewriteProvider, settings: chat_config.ChatSettings
    ) -> None:
        # Read through the module so the lock is checked at call time.
        if chat_config.CONTEXTUALIZATION_ACTIVATION_APPROVED is not True:
            raise chat_config.ChatConfigError(
                "contextualization activation is not approved in this build"
            )
        if (
            type(settings) is not chat_config.ChatSettings
            or settings.contextualization_enabled is not True
        ):
            raise chat_config.ChatConfigError("contextualization is not enabled")
        self._provider = provider
        self._settings = settings

    def __call__(
        self, db: Session, *, owner_id: int, request_id: int, question: str
    ) -> ContextDecision:
        """Decide how ``request_id`` goes on. ``db`` must have no transaction open."""
        if type(question) is not str:
            raise TypeError("question must be a str")

        def decide(
            reason: ContextReason, rewrite: Contextualization | None = None
        ) -> ContextDecision:
            return _decide(request_id, question, reason, rewrite)

        # 1. The conversation comes from the owner's stored request, never from a caller.
        failed = False
        try:
            stored = get_request_result(db, owner_id, request_id)
        except Exception:  # noqa: BLE001
            failed = True
        if failed or (stored is not None and type(stored) is not RequestResult):
            _rollback_if_open(db)
            return decide(ContextReason.REQUEST_LOOKUP_FAILED)
        if stored is None:
            return decide(ContextReason.REQUEST_NOT_FOUND)
        if stored.conversation_id is None:
            return decide(ContextReason.NO_CONVERSATION)

        # 2. History, in its own transaction, closed before anything is reserved.
        problem = None
        try:
            turns = _read_history(db, owner_id, stored.conversation_id)
        except (HistoryError, SQLAlchemyError):
            problem = ContextReason.HISTORY_UNAVAILABLE
        except Exception:  # noqa: BLE001
            problem = ContextReason.UNEXPECTED_ERROR
        if problem is not None:
            _rollback_if_open(db)
            return decide(problem)

        # 3. Plan. History was validated above, so plan_rewrite does not log its own error.
        failed = False
        try:
            plan = plan_rewrite(question, turns, conversation_id=stored.conversation_id)
        except Exception:  # noqa: BLE001
            failed = True
        if failed:
            _rollback_if_open(db)
            return decide(ContextReason.UNEXPECTED_ERROR)
        if (
            type(plan) is Contextualization
            and plan.status is not ContextStatus.REWRITTEN
        ):
            return decide(ContextReason.PLAN_FALLBACK, plan)
        if type(plan) is not RewritePlan:
            return decide(ContextReason.UNEXPECTED_ERROR)

        # 4. Reserve.
        failed = False
        try:
            reservation = start_rewrite_attempt(
                db,
                owner_id,
                request_id,
                reserved_tokens=plan.reservation_tokens,
                daily_limit_tokens=self._settings.daily_token_limit,
                lease_seconds=chat_config.LEASE_SECONDS,
            )
        except Exception:  # noqa: BLE001
            failed = True
        if failed:
            _rollback_if_open(db)
            return decide(ContextReason.RESERVATION_FAILED)
        # The type checks matter: a plain string equals a member of this str enum.
        if (
            type(reservation) is not RewriteStartResult
            or type(reservation.outcome) is not RewriteStartOutcome
        ):
            return decide(ContextReason.RESERVATION_UNRECOGNIZED)
        if reservation.outcome is not RewriteStartOutcome.STARTED:
            return decide(
                _RESERVATION_REFUSALS.get(
                    reservation.outcome, ContextReason.RESERVATION_UNRECOGNIZED
                )
            )
        attempt_id = reservation.attempt_id

        # 5. Mark the call started, and commit, before the provider is touched.
        failed = False
        try:
            marked = mark_llm_started(db, attempt_id)
        except Exception:  # noqa: BLE001
            failed = True
        if failed:
            return decide(_release_unmarked(db, attempt_id))
        if marked is not TransitionOutcome.APPLIED:
            return decide(ContextReason.START_MARK_REFUSED)

        # 6. One provider call, only with no transaction open.
        if db.in_transaction():
            db.rollback()
            return decide(ContextReason.TRANSACTION_OPEN)
        raised = False
        try:
            result = self._provider.rewrite(
                plan.system_message,
                plan.user_message,
                max_completion_tokens=MAX_REWRITE_COMPLETION_TOKENS,
            )
        except Exception:  # noqa: BLE001
            raised = True
        usable = not raised and type(result) is ProviderResult

        # 7. Settle. Nothing goes on unless the settlement was applied.
        failed = False
        try:
            if usable:
                settled = settle_rewrite(db, attempt_id, result)
            else:
                settled = settle_rewrite_raised(db, attempt_id)
        except Exception:  # noqa: BLE001
            failed = True
        if failed:
            _rollback_if_open(db)
            return decide(ContextReason.SETTLEMENT_FAILED)
        if settled is not TransitionOutcome.APPLIED:
            return decide(ContextReason.SETTLEMENT_REFUSED)
        if not usable:
            return decide(ContextReason.PROVIDER_CALL_FAILED)

        # 8. Only now may the rewritten text be used.
        problem = None
        try:
            interpreted = interpret_rewrite(plan, result)
        except (TypeError, ValueError):
            problem = ContextReason.INTERPRETATION_FAILED
        except Exception:  # noqa: BLE001
            problem = ContextReason.UNEXPECTED_ERROR
        if problem is not None:
            return decide(problem)
        if type(interpreted) is not Contextualization:
            return decide(ContextReason.UNEXPECTED_ERROR)
        if interpreted.status is ContextStatus.REWRITTEN:
            return decide(ContextReason.REWRITE_ACCEPTED, interpreted)
        return decide(ContextReason.REWRITE_NOT_USED, interpreted)


def _read_history(
    db: Session, owner_id: int, conversation_id: int
) -> tuple[HistoryTurn, ...] | None:
    """Recent turns, checked usable. On an error the caller must roll back.

    The transaction is begun and committed explicitly: inside ``with db.begin():`` a failed
    rollback could not be told apart from the error that caused it.
    """
    db.begin()
    turns = load_recent_turns(db, owner_id=owner_id, conversation_id=conversation_id)
    db.commit()
    # Raises HistoryError here rather than inside plan_rewrite, which would log it.
    select_previous_questions(turns)
    return turns


def _release_unmarked(db: Session, attempt_id: int) -> ContextReason:
    """After the start marker raised: release the attempt if it provably never started.

    ``fail_before_call`` applies only to an attempt without the marker, so ``APPLIED``
    means no call was issued and the charge is settled at zero.
    """
    _rollback_if_open(db)
    failed = False
    try:
        released = fail_before_call(db, attempt_id, codes.INTERNAL_ERROR)
    except Exception:  # noqa: BLE001
        failed = True
    if failed:
        _rollback_if_open(db)
        return ContextReason.START_MARK_FAILED
    if released is TransitionOutcome.APPLIED:
        return ContextReason.RELEASED_BEFORE_CALL
    return ContextReason.START_MARK_FAILED


def _rollback_if_open(db: Session) -> None:
    """Close a transaction an error may have left open. A failure here propagates."""
    if db.in_transaction():
        db.rollback()


def _decide(
    request_id: int,
    question: str,
    reason: ContextReason,
    rewrite: Contextualization | None,
) -> ContextDecision:
    """Build the decision ``reason`` calls for and log it, without any text."""
    action, stop_kind = _REASON_RULES[reason]
    if action is ContextAction.USE_ORIGINAL:
        decision = ContextDecision(action, reason, original_question=question)
    elif action is ContextAction.USE_REWRITE:
        decision = ContextDecision(action, reason, rewrite=rewrite)
    else:
        decision = ContextDecision(action, reason, stop_kind=stop_kind)
    logger.log(
        logging.WARNING if action is ContextAction.STOP else logging.INFO,
        "contextualization decision: request_id=%s outcome=%s",
        request_id if type(request_id) is int else None,
        reason.name if rewrite is None else rewrite.status.name,
    )
    return decision
