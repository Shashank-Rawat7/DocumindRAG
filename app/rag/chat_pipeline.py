"""Chat answer pipeline (Component 12 / C9.5b).

Part 1 is the recovery protocol R1-R4 that every pipeline entry for an EXISTING request runs
first (plain functions over the C8 services). Part 2 is the LangGraph orchestration
``run_chat_pipeline`` that calls it and then runs one generation (see its docstring).

Recovery protocol (approved C9.5 plan, revised D3)
--------------------------------------------------
Replays carry the same request body, so the pipeline is always handed the question; the request
row stores only its hash. Every entry runs:

R1  Load the request, scoped to its owner.
      not found / another owner's -> NOT_FOUND
      succeeded                   -> REPLAY_SUCCEEDED (the stored result)
      failed                      -> REPLAY_FAILED (the stored error code)
R2  ``expire_stale_attempt``: one fenced UPDATE, idempotent. After it returns, an attempt whose
    lease had expired is settled by someone (this worker or a concurrent one).
R3  Read the attempt history in one read-only statement.
      a running attempt exists (its lease is live) -> IN_PROGRESS_ELSEWHERE, nothing written
      an attempt that reached the provider and is not a 429 (a "terminal-started" attempt:
      succeeded, failed_with_usage, uncertain, rejected) exists -> R4
      otherwise -> PROCEED (no attempt, or only unstarted / rate_limited ones: states S1, S3, S4)
R4  Finalize: ``fail_request`` with the terminal attempt's own error code (``lease_expired``
    after an expiry), ``internal_error`` if it has none. This path never retrieves, never calls
    ``start_attempt`` and never calls the provider, so recovery can never start a second paid
    generation; C9.5a enforces the same rule again inside ``start_attempt``.
      FAILED (this call)            -> FINALIZED
      already finalized by another  -> the stored state (REPLAY_FAILED / REPLAY_SUCCEEDED)
      an attempt is running again   -> IN_PROGRESS_ELSEWHERE

Only generation attempts are "terminal-started" (R5.2): a rewrite attempt counts as running,
but whatever status it settles in, it never finalizes the request.

State S5 (the request is in_progress and the terminal attempt is ``uncertain`` with
``lease_expired``) is the one intermediate state this protocol creates: it exists between R2
committing and R4 committing. A crash there is harmless, because every later entry runs R1-R4
again and finalizes. A ``succeeded`` attempt on an in_progress request cannot be produced by the
C8 services (publishing settles the attempt and the request in one transaction); the only
legitimate way to see it here is a publish that committed between R1 and R3, which is re-read
and reported as a replay. Anything else is reported as INCONSISTENT and nothing is written.

Tagged answers (CP5) are used only when ``settings.answer_tags_enabled`` is on, which the
activation lock in ``chat_config`` keeps off. Then ``prepare`` uses prompt V3, and publishing
parses the envelope (failing the request when there is no sound one), resolves citations on the
parsed body, attributes the answer and stores the attribution with the message. A replay returns what was stored and parses nothing.

General answers (CP3.1) are used only when ``settings.general_answers_enabled`` is on, which its
own activation lock in ``chat_config`` keeps off, AND retrieval returned no chunk at all, AND the
owner has no document in any state (CP3.2). Then ``prepare`` builds the prompt without document
text, and publishing stores the answer with the server-assigned source ``general``. With any
chunk retrieved nothing changes: relevance is not judged here. With no chunk, the setting off
still fails as ``no_context``, and so does an owner who has a document that cannot be searched,
unless hybrid answers are on (CP2).

Hybrid answers (CP6.2) are used only when ``settings.hybrid_answers_enabled`` is on and chunks
were retrieved. The hybrid prompt is used only if it renders exactly the sources the document
prompt would, in the same order; otherwise the document prompt is used and the log says why.
Publishing is the same as for a document answer: no attribution is stored. With no chunk and
general answers also on, the general prompt is used whether or not the owner has documents.

Logging: ids and outcome names only, never the question, an answer, a chunk or an exception text.

Conversation history (CP4) is optional and off unless a caller passes ``history``, which the
API does only while ``settings.history_enabled`` is on (locked off). The reader is called after
the prompt without history has been built, with the room its sources leave, so history never
changes retrieval or which chunks are rendered. Any failure keeps the prompt without history.
A replay reads no history. The current turn is not in it: messages are stored only on publish.
This module imports no history module; ``HistoryReader`` defines what it accepts.

Contextualization (R5.3.4 Stage C) is optional and off unless a caller passes ``contextualizer``.
This module has no dependency on any contextualization module. What it accepts is defined here,
structurally, by ``Contextualizer`` and ``ContextDecisionContract``.
"""

from __future__ import annotations

import logging
import time
from collections.abc import Callable
from dataclasses import dataclass
from enum import Enum
from typing import Any, Final, Protocol, TypedDict

from langgraph.graph import END, START, StateGraph
from sqlalchemy import exists, select
from sqlalchemy.orm import Session

from app.core.chat_config import LEASE_SECONDS, TOP_K, ChatSettings
from app.core.timing import chat_request_context, timed
from app.models.chat_request_attempt import ChatRequestAttempt
from app.models.document import Document
from app.rag import chat_error_codes as codes
from app.rag.chat_answer_tags import (
    ENVELOPE_FAILURES,
    AnswerSource,
    Attribution,
    attribute_answer,
    parse_tagged_answer,
)
from app.rag.chat_attempt_lifecycle import (
    TransitionOutcome,
    expire_stale_attempt,
    fail_before_call,
    mark_llm_started,
    mark_rate_limited,
)
from app.rag.chat_attempt_start import (
    _NON_RETRYABLE_STARTED_STATUSES as TERMINAL_STARTED_STATUSES,
)
from app.rag.chat_attempt_start import AttemptStartOutcome, start_attempt
from app.rag.chat_citations import resolve_citations
from app.rag.chat_idempotency import ChatIdempotencyError
from app.rag.chat_prompt import (
    BuiltPrompt,
    NoUsableContextError,
    PromptBuildError,
    add_history,
    build_general_prompt,
    build_hybrid_prompt,
    build_prompt,
    history_room,
)
from app.rag.chat_provider import (
    ChatProvider,
    ProviderResult,
    SettlementAction,
    settlement_action,
)
from app.rag.chat_request_finalization import (
    FailAfterGenerationOutcome,
    FailOutcome,
    PublishOutcome,
    PublishResult,
    RejectOutcome,
    RequestResult,
    fail_request,
    fail_request_after_generation,
    get_request_result,
    publish_success,
    reject_and_fail_request,
)
from app.rag.embedder import Embedder, EmbeddingInputTooLongError, get_embedder
from app.rag.retrieval import RetrievalRequestError, retrieve_chunks

__all__ = [
    "AttemptSummary",
    "ContextDecisionContract",
    "ContextRewriteContract",
    "Contextualizer",
    "FailureKind",
    "HistoryReader",
    "PipelineArgumentError",
    "PipelineOutcome",
    "PipelineResult",
    "RecoveryOutcome",
    "RecoveryResult",
    "TerminalAttempt",
    "finalize_after_terminal_attempt",
    "read_attempt_summary",
    "recover_request",
    "run_chat_pipeline",
]

logger = logging.getLogger("documind")

_INT32_MAX: Final = 2_147_483_647
_TAGGED_PROMPT_VERSION: Final = "v3"  # the prompt that asks for the answer envelope
# Stored as answer_format when the server alone assigned the source (CP3.1): no model tag exists.
_SERVER_ANSWER_FORMAT: Final = "server-v1"

# The decision contract's vocabulary: the ``value`` of each enum member a decision carries.
_USE_ORIGINAL: Final = "use_original"
_USE_REWRITE: Final = "use_rewrite"
_STOP: Final = "stop"
_REWRITTEN: Final = "rewritten"
_STOP_FINALIZED: Final = "finalized"
_STOP_NOT_FOUND: Final = "not_found"
_STOP_RUNNING_ELSEWHERE: Final = "running_elsewhere"
_STOP_HALTED: Final = "halted"


class PipelineArgumentError(ChatIdempotencyError):
    """An argument has an invalid type or value."""


class RecoveryOutcome(str, Enum):
    NOT_FOUND = "not_found"
    REPLAY_SUCCEEDED = "replay_succeeded"  # request.* holds the stored result
    REPLAY_FAILED = "replay_failed"  # error_code holds the stored code
    IN_PROGRESS_ELSEWHERE = (
        "in_progress_elsewhere"  # a live attempt exists; nothing written
    )
    FINALIZED = "finalized"  # this call failed the request (error_code)
    PROCEED = "proceed"  # no terminal-started attempt, nothing running: normal flow
    INCONSISTENT = (
        "inconsistent"  # a state the C8 services cannot produce; nothing written
    )


@dataclass(frozen=True, slots=True)
class RecoveryResult:
    outcome: RecoveryOutcome
    request: RequestResult | None = None  # replay outcomes: the stored state
    error_code: str | None = None  # REPLAY_FAILED and FINALIZED


@dataclass(frozen=True, slots=True)
class TerminalAttempt:
    attempt_id: int
    status: str  # one of TERMINAL_STARTED_STATUSES
    error_code: str | None


@dataclass(frozen=True, slots=True)
class AttemptSummary:
    running: bool  # any attempt of the request is running
    terminal: (
        TerminalAttempt | None
    )  # the lowest-numbered terminal-started generation attempt, if any


def _check_id(name: str, value: object) -> None:
    if type(value) is not int or value < 1 or value > _INT32_MAX:
        raise PipelineArgumentError(f"{name} must be a positive integer")


def read_attempt_summary(db: Session, request_id: int) -> AttemptSummary:
    """One read-only statement over the request's whole attempt history (own transaction)."""
    _check_id("request_id", request_id)
    attempt = ChatRequestAttempt
    with db.begin():
        history = db.execute(
            select(attempt.id, attempt.status, attempt.error_code, attempt.purpose)
            .where(attempt.request_id == request_id)
            .order_by(attempt.attempt_number)
        ).all()
    running = any(row.status == "running" for row in history)
    terminal = next(
        (
            TerminalAttempt(row.id, row.status, row.error_code)
            for row in history
            if row.purpose == "generation" and row.status in TERMINAL_STARTED_STATUSES
        ),
        None,
    )
    return AttemptSummary(running=running, terminal=terminal)


def _replay(stored: RequestResult) -> RecoveryResult:
    if stored.status == "succeeded":
        return RecoveryResult(RecoveryOutcome.REPLAY_SUCCEEDED, request=stored)
    if stored.status == "failed":
        return RecoveryResult(
            RecoveryOutcome.REPLAY_FAILED, request=stored, error_code=stored.error_code
        )
    return RecoveryResult(RecoveryOutcome.INCONSISTENT, request=stored)


def _finalization_code(terminal: TerminalAttempt) -> str:
    code = terminal.error_code
    if code is not None and codes.ERROR_CODE_PATTERN.fullmatch(code) is not None:
        return code
    return codes.INTERNAL_ERROR


def finalize_after_terminal_attempt(
    db: Session, owner_id: int, request_id: int
) -> RecoveryResult:
    """R3 + R4: finalize a request whose attempt already reached the provider.

    PRECONDITION. This function does NOT perform R2 (``expire_stale_attempt``). It may be
    called only (a) right after ``recover_request`` has run R2, or (b) after ``start_attempt``
    has answered GENERATION_ALREADY_ATTEMPTED (a worker raced past an earlier look at the
    history). It is not a substitute for ``recover_request``: an expired-but-still-running
    attempt must go through R2 first, otherwise R3 sees it as running and reports
    IN_PROGRESS_ELSEWHERE for a lease nobody will ever settle.

    Writes at most one thing: ``fail_request``.
    """
    _check_id("owner_id", owner_id)
    _check_id("request_id", request_id)
    summary = read_attempt_summary(db, request_id)
    if summary.running:
        return RecoveryResult(RecoveryOutcome.IN_PROGRESS_ELSEWHERE)
    terminal = summary.terminal
    if terminal is None:
        return RecoveryResult(RecoveryOutcome.PROCEED)
    if terminal.status == "succeeded":
        # Only a publish that committed after R1 can explain this: re-read and report it.
        stored = get_request_result(db, owner_id, request_id)
        if stored is None:
            return RecoveryResult(RecoveryOutcome.NOT_FOUND)
        result = _replay(stored)
        if result.outcome is RecoveryOutcome.INCONSISTENT:
            logger.error("chat recovery request_id=%s inconsistent", request_id)
        return result

    code = _finalization_code(terminal)
    failed = fail_request(db, owner_id, request_id, code)
    if failed.outcome is FailOutcome.FAILED:
        logger.info("chat recovery request_id=%s finalized code=%s", request_id, code)
        return RecoveryResult(RecoveryOutcome.FINALIZED, error_code=code)
    if failed.outcome is FailOutcome.ATTEMPT_RUNNING:
        return RecoveryResult(RecoveryOutcome.IN_PROGRESS_ELSEWHERE)
    if failed.outcome is FailOutcome.NOT_FOUND:
        return RecoveryResult(RecoveryOutcome.NOT_FOUND)
    # ALREADY_FINALIZED: another worker finalized it first; report what is stored.
    stored = get_request_result(db, owner_id, request_id)
    if stored is None:
        return RecoveryResult(RecoveryOutcome.NOT_FOUND)
    return _replay(stored)


def recover_request(db: Session, owner_id: int, request_id: int) -> RecoveryResult:
    """R1-R4 for one existing request; see the module docstring."""
    _check_id("owner_id", owner_id)
    _check_id("request_id", request_id)
    stored = get_request_result(db, owner_id, request_id)  # R1
    if stored is None:
        return RecoveryResult(RecoveryOutcome.NOT_FOUND)
    if stored.status != "in_progress":
        return _replay(stored)
    expire_stale_attempt(db, request_id)  # R2
    return finalize_after_terminal_attempt(db, owner_id, request_id)  # R3, R4


# ---------------------------------------------------------------------------------------------
# Part 2: orchestration
# ---------------------------------------------------------------------------------------------


class PipelineOutcome(str, Enum):
    ANSWERED = "answered"  # this call published the answer (``published``)
    REPLAYED_SUCCESS = "replayed_success"  # already succeeded (``request``)
    REPLAYED_FAILURE = "replayed_failure"  # already failed (``error_code``)
    FAILED = "failed"  # this call failed the request (``error_code``, ``failure_kind``)
    IN_PROGRESS_ELSEWHERE = (
        "in_progress_elsewhere"  # a live attempt is running; nothing written
    )
    STOPPED = "stopped"  # this worker lost its fence; nothing it did is persisted
    NOT_FOUND = "not_found"
    INCONSISTENT = (
        "inconsistent"  # a state the C8 services cannot produce; nothing written
    )


class FailureKind(str, Enum):
    """Why a pre-provider failure happened (both persist ``internal_error``)."""

    INVALID_INPUT = (
        "invalid_input"  # expected validation failure (bad question, bad argument)
    )
    UNEXPECTED = "unexpected"  # embedder / retrieval-integrity / anything else


@dataclass(frozen=True, slots=True)
class PipelineResult:
    outcome: PipelineOutcome
    error_code: str | None = None  # FAILED and REPLAYED_FAILURE
    failure_kind: FailureKind | None = None  # FAILED, only for D8 failures
    request: RequestResult | None = None  # replays
    published: PublishResult | None = None  # ANSWERED


class ContextRewriteContract(Protocol):
    """The ``rewrite`` of a USE_REWRITE decision."""

    @property
    def status(self) -> Enum: ...  # value "rewritten"

    @property
    def original_question(self) -> str: ...  # the question the contextualizer was given

    @property
    def query(self) -> str: ...  # storable, and different from the original


class ContextDecisionContract(Protocol):
    """A contextualizer's answer. All five attributes are required, whatever the action.

    action       ``original_question``  ``rewrite``  ``stop_kind``  ``query``
    use_original the given question     None         None           the given question
    use_rewrite  None                   a rewrite    None           ``rewrite.query``
    stop         None                   None         a stop kind    None

    ``action``, ``stop_kind`` and ``rewrite.status`` are ``Enum`` members, matched by their
    ``value``; a plain string is refused. Stop kinds: "not_found", "finalized",
    "running_elsewhere", "halted". Texts are exact ``str`` objects.
    """

    @property
    def action(self) -> Enum: ...

    @property
    def original_question(self) -> str | None: ...

    @property
    def rewrite(self) -> ContextRewriteContract | None: ...

    @property
    def stop_kind(self) -> Enum | None: ...

    @property
    def query(self) -> str | None: ...


class Contextualizer(Protocol):
    """Called with no transaction open on ``db``, and must leave none open."""

    def __call__(
        self, db: Session, *, owner_id: int, request_id: int, question: str
    ) -> ContextDecisionContract: ...


class HistoryReader(Protocol):
    """Returns the formatted history block of the request's conversation, or "".

    Called with no transaction open on ``db``, and must leave none open. ``token_budget`` is
    the most the block may cost by ``estimate_tokens``.
    """

    def __call__(self, db: Session, *, owner_id: int, token_budget: int) -> str: ...


class _State(TypedDict, total=False):
    route: str
    result: PipelineResult
    query: str  # what retrieval and the prompt use; the stored question is unchanged
    prompt: BuiltPrompt
    general: bool  # the prompt carries no document text (CP3.1)
    attempt_id: int
    provider_result: ProviderResult
    retried: bool


_Node = Callable[[_State], dict[str, Any]]


def _is_storable(text: object) -> bool:
    """True when ``text`` is safe to persist AND has visible content.

    Deliberately a little stricter than ``_check_content`` / ck_messages_content_not_blank,
    which treat only spaces as blank: here ANY whitespace-only string (tabs, newlines, NBSP...)
    is refused, so such an answer fails as ``invalid_response`` instead of being published as an
    empty-looking message. Everything ``_is_storable`` accepts, ``publish_success`` accepts, so
    ``FinalizationArgumentError`` cannot escape from content.
    """
    if type(text) is not str or text.strip() == "" or "\x00" in text:
        return False
    try:
        text.encode("utf-8")
    except UnicodeEncodeError:
        return False
    return True


def _recovery_to_result(recovered: RecoveryResult) -> PipelineResult | None:
    """Map a terminal recovery outcome; None means PROCEED."""
    outcome = recovered.outcome
    if outcome is RecoveryOutcome.PROCEED:
        return None
    if outcome is RecoveryOutcome.NOT_FOUND:
        return PipelineResult(PipelineOutcome.NOT_FOUND)
    if outcome is RecoveryOutcome.REPLAY_SUCCEEDED:
        return PipelineResult(
            PipelineOutcome.REPLAYED_SUCCESS, request=recovered.request
        )
    if outcome is RecoveryOutcome.REPLAY_FAILED:
        return PipelineResult(
            PipelineOutcome.REPLAYED_FAILURE,
            error_code=recovered.error_code,
            request=recovered.request,
        )
    if outcome is RecoveryOutcome.FINALIZED:
        return PipelineResult(PipelineOutcome.FAILED, error_code=recovered.error_code)
    if outcome is RecoveryOutcome.IN_PROGRESS_ELSEWHERE:
        return PipelineResult(PipelineOutcome.IN_PROGRESS_ELSEWHERE)
    return PipelineResult(PipelineOutcome.INCONSISTENT)


def _owner_has_documents(db: Session, owner_id: int) -> bool:
    """Whether the owner has at least one document, in any state (CP3.2).

    One EXISTS query filtered on the owner only: no status is looked at and no document
    column is returned. It runs in the caller's transaction.
    """
    return bool(db.scalar(select(exists().where(Document.owner_id == owner_id))))


def _stored_replay(db: Session, owner_id: int, request_id: int) -> PipelineResult:
    """Another worker finalized the request first: report what is stored."""
    stored = get_request_result(db, owner_id, request_id)
    if stored is None:
        return PipelineResult(PipelineOutcome.NOT_FOUND)
    mapped = _recovery_to_result(_replay(stored))
    return (
        mapped if mapped is not None else PipelineResult(PipelineOutcome.INCONSISTENT)
    )


def _fail_without_attempt(
    db: Session,
    owner_id: int,
    request_id: int,
    code: str,
    kind: FailureKind | None = None,
) -> PipelineResult:
    """``fail_request``: no attempt of this worker is running, so nothing is charged."""
    with timed("chat.persist.fail_request"):
        failed = fail_request(db, owner_id, request_id, code)
    if failed.outcome is FailOutcome.FAILED:
        logger.info("chat pipeline request_id=%s failed code=%s", request_id, code)
        return PipelineResult(
            PipelineOutcome.FAILED, error_code=code, failure_kind=kind
        )
    if failed.outcome is FailOutcome.ATTEMPT_RUNNING:
        return PipelineResult(PipelineOutcome.IN_PROGRESS_ELSEWHERE)
    if failed.outcome is FailOutcome.NOT_FOUND:
        return PipelineResult(PipelineOutcome.NOT_FOUND)
    return _stored_replay(db, owner_id, request_id)


def _fail_after_generation(
    db: Session,
    owner_id: int,
    request_id: int,
    attempt_id: int,
    code: str,
    result: ProviderResult | None = None,
) -> PipelineResult:
    """Settle this worker's started attempt (usage if reported, else reservation) and fail."""
    usage = result.usage if result is not None else None
    with timed("chat.persist.fail_after_generation"):
        settled = fail_request_after_generation(
            db,
            owner_id,
            request_id,
            attempt_id,
            code,
            usage.prompt_tokens if usage is not None else None,
            usage.completion_tokens if usage is not None else None,
        )
    if settled.outcome is FailAfterGenerationOutcome.FAILED:
        logger.info("chat pipeline request_id=%s failed code=%s", request_id, code)
        return PipelineResult(PipelineOutcome.FAILED, error_code=code)
    if settled.outcome is FailAfterGenerationOutcome.ALREADY_FINALIZED:
        return _stored_replay(db, owner_id, request_id)
    # REQUEST_NOT_FOUND, NOT_RUNNING, LEASE_EXPIRED, WRONG_PHASE: this worker lost its fence.
    logger.warning(
        "chat pipeline request_id=%s stopped outcome=%s",
        request_id,
        settled.outcome.value,
    )
    return PipelineResult(PipelineOutcome.STOPPED)


def _rollback_if_open(db: Session) -> None:
    if db.in_transaction():
        db.rollback()


def _enum_value(member: object) -> str | None:
    """The text value of an ``Enum`` member; None for anything else."""
    if isinstance(member, Enum) and type(member.value) is str:
        return member.value
    return None


def _is_exactly(value: object, text: str) -> bool:
    return type(value) is str and value == text


def _read_decision(
    decision: object, question: str
) -> tuple[str | None, PipelineOutcome | None] | None:
    """Check an answer against ``ContextDecisionContract``. None means it does not satisfy it.

    ``(query, None)``    go on with ``query``.
    ``(None, outcome)``  STOP; ``outcome`` is None for a finalized request (run recovery).
    """
    try:
        # Each attribute is read once, so what is checked is what is used.
        action = _enum_value(decision.action)
        original = decision.original_question
        rewrite = decision.rewrite
        stop_kind = decision.stop_kind
        query = decision.query

        if action == _USE_ORIGINAL:
            if (
                stop_kind is None
                and rewrite is None
                and _is_exactly(original, question)
                and _is_exactly(query, question)
            ):
                return query, None
        elif action == _USE_REWRITE:
            if stop_kind is None and original is None and rewrite is not None:
                status = _enum_value(rewrite.status)
                source = rewrite.original_question
                rewritten = rewrite.query
                if (
                    status == _REWRITTEN
                    and _is_exactly(source, question)
                    and _is_storable(rewritten)
                    and rewritten != question
                    and _is_exactly(query, rewritten)
                ):
                    return rewritten, None
        elif action == _STOP and original is None and rewrite is None and query is None:
            kind = _enum_value(stop_kind)
            if kind == _STOP_FINALIZED:
                return None, None
            if kind == _STOP_NOT_FOUND:
                return None, PipelineOutcome.NOT_FOUND
            if kind == _STOP_RUNNING_ELSEWHERE:
                return None, PipelineOutcome.IN_PROGRESS_ELSEWHERE
            if kind == _STOP_HALTED:
                return None, PipelineOutcome.STOPPED
    except Exception:  # noqa: BLE001 - a missing or failing attribute is a malformed answer
        return None
    return None


def _hybrid_or_document_prompt(
    request_id: int, query: str, chunks: list
) -> BuiltPrompt:
    """The hybrid prompt if it keeps the document prompt's sources, else the document prompt.

    Document evidence comes before general knowledge (CP6.2). Only the two errors the builders
    raise for a prompt that cannot be fitted fall back; anything else propagates. A failure of
    the document prompt is not caught here: it is the pipeline's usual failure.
    """
    document = build_prompt(query, chunks)
    try:
        hybrid = build_hybrid_prompt(query, chunks)
    except (NoUsableContextError, PromptBuildError) as exc:
        unused = type(exc).__name__
    else:
        if _source_identities(hybrid) == _source_identities(document):
            logger.info("chat pipeline request_id=%s prompt=hybrid", request_id)
            return hybrid
        unused = "fewer_sources"
    logger.info(
        "chat pipeline request_id=%s prompt=document hybrid_unused=%s",
        request_id,
        unused,
    )
    return document


def _source_identities(prompt: BuiltPrompt) -> list[tuple[int, int]]:
    """Which chunk was rendered as which marker, in order."""
    return [(source.marker, source.chunk.chunk_id) for source in prompt.sources]


def _with_history(
    db: Session,
    owner_id: int,
    request_id: int,
    prompt: BuiltPrompt,
    history: HistoryReader,
) -> BuiltPrompt:
    """``prompt`` with the conversation history if it can be had, otherwise ``prompt``.

    History is never a reason to fail a request. A failed rollback does propagate.
    """
    try:
        room = history_room(prompt)
        if room < 1:
            return prompt
        block = history(db, owner_id=owner_id, token_budget=room)
        if db.in_transaction():
            logger.warning(
                "chat pipeline request_id=%s history left_transaction_open", request_id
            )
        elif type(block) is str and block:
            return add_history(prompt, block)
    except Exception as exc:  # noqa: BLE001 - answer without history
        logger.warning(
            "chat pipeline request_id=%s history %s", request_id, type(exc).__name__
        )
    _rollback_if_open(db)
    return prompt


def run_chat_pipeline(
    db: Session,
    *,
    owner_id: int,
    request_id: int,
    question: str,
    provider: ChatProvider,
    settings: ChatSettings,
    embedder: Embedder | None = None,
    sleep: Callable[[float], None] = time.sleep,
    contextualizer: Contextualizer | None = None,
    history: HistoryReader | None = None,
) -> PipelineResult:
    """Answer one registered request. Every call runs recovery first, so replays are safe.

    Graph: recover -> [contextualize ->] prepare -> start -> mark_started -> generate -> settle
    (-> start, once, after a 429 with a usable retry-after). Each provider outcome reaches
    exactly one settlement path (``settlement_action``):

        PUBLISH          publish_success (zero citations are published; D9)
        FAIL_WITH_USAGE  fail_request_after_generation (UNUSABLE; usage if reported)
        MARK_UNCERTAIN   fail_request_after_generation (reservation stays charged)
        MARK_REJECTED    reject_and_fail_request (one transaction, charge 0)
        MARK_RATE_LIMITED mark_rate_limited, then one retry or fail_request

    A completed answer is published exactly as generated: invalid citation markers stay in
    the text, get no citation, and only their number is logged. It fails as
    ``invalid_response`` if it is nothing but invalid markers outside code and whitespace,
    or is not storable.

    With ``settings.general_answers_enabled``, a question for which retrieval returns no chunk,
    from an owner who has no document at all (or, with ``hybrid_answers_enabled``, from any
    owner), is answered from the model's general knowledge instead of failing as ``no_context``.
    Quota, settlement, retry and publication rules are the same; the answer has no citations and
    is stored with the source ``general``.

    With ``settings.answer_tags_enabled``, a reply without a sound, non-empty envelope
    (``ENVELOPE_FAILURES``) fails as ``invalid_response``: nothing of it is published, usage is
    charged as for any other unusable reply, and a replay returns the same failure. Otherwise
    "the answer" above is the envelope's body, and the same two rules apply to it. Attribution
    never fails a request: a claim that cannot be accepted is stored as ``unlabelled``.

    ``contextualizer`` (see ``Contextualizer``) adds one node after recovery; it is skipped
    for a question that is not storable, which ``prepare`` then fails as before. It is called
    with no transaction open, as ``contextualizer(db, owner_id=..., request_id=...,
    question=...)``. USE_ORIGINAL and USE_REWRITE set the query that is embedded and put in the
    prompt; the published user message is always ``question``. STOP never reaches preparation:

        FINALIZED          recovery runs again and its result is returned; PROCEED from it is
                           INCONSISTENT. No response is ever built from the decision.
        NOT_FOUND          NOT_FOUND
        RUNNING_ELSEWHERE  IN_PROGRESS_ELSEWHERE
        HALTED             STOPPED; the request is left as it is

    An answer that is not a valid decision is INCONSISTENT, and a transaction left open by the
    contextualizer is rolled back and the call is STOPPED; neither goes on with the original
    question. An exception from the contextualizer propagates unchanged, after any transaction
    it left open is rolled back.

    ``history`` (see ``HistoryReader``) adds earlier turns to the prompt, within the same
    prompt budget. Retrieval, source markers, citations and what is published are unchanged;
    the reservation grows with the larger prompt.

    A raised exception from ``provider.generate`` is settled as UNCERTAIN / ``internal_error``.
    Retrieval and generation never run inside a database transaction: the question is embedded
    first (D11), retrieval is one short read-only transaction, and the session must arrive with
    no transaction open. Nothing is logged but ids, outcome names, exception class names, the
    number of invalid citation markers and, on the ``documind.timing`` logger, stage names,
    durations, an ok/error status and whole-number counts.
    """
    _check_id("owner_id", owner_id)
    _check_id("request_id", request_id)
    if db.in_transaction():
        raise PipelineArgumentError("the session must have no transaction in progress")

    def done(result: PipelineResult) -> dict[str, Any]:
        return {"route": "end", "result": result}

    def recover(state: _State) -> dict[str, Any]:
        with timed("chat.recovery"):
            recovered = recover_request(db, owner_id, request_id)
        mapped = _recovery_to_result(recovered)
        if mapped is not None:
            return done(mapped)
        if contextualizer is not None and _is_storable(question):
            return {"route": "contextualize"}
        return {"route": "prepare", "query": question}

    def contextualize(state: _State) -> dict[str, Any]:
        # Recovery closes its own transactions. If one is open anyway, nothing is discarded.
        if db.in_transaction():
            return done(_stopped("contextualize transaction_open"))
        try:
            decision = contextualizer(
                db, owner_id=owner_id, request_id=request_id, question=question
            )
        except BaseException:
            # As below: none was open before the call. The error itself is not handled.
            _rollback_if_open(db)
            raise
        # None was open before the call, so an open one is the contextualizer's own.
        if db.in_transaction():
            db.rollback()
            return done(_stopped("contextualize left_transaction_open"))
        read = _read_decision(decision, question)
        if read is None:
            logger.error(
                "chat pipeline request_id=%s invalid contextualization decision",
                request_id,
            )
            return done(PipelineResult(PipelineOutcome.INCONSISTENT))
        query, stop = read
        if query is not None:
            return {"route": "prepare", "query": query}
        if stop is None:  # finalized: only recovery may say what is stored
            mapped = _recovery_to_result(recover_request(db, owner_id, request_id))
            if mapped is None:
                logger.error(
                    "chat pipeline request_id=%s contextualization inconsistent",
                    request_id,
                )
                return done(PipelineResult(PipelineOutcome.INCONSISTENT))
            return done(mapped)
        if stop is PipelineOutcome.STOPPED:
            return done(_stopped("contextualize halted"))
        return done(PipelineResult(stop))

    def prepare(state: _State) -> dict[str, Any]:
        query = state["query"]
        if not _is_storable(question):
            return done(
                _fail_without_attempt(
                    db,
                    owner_id,
                    request_id,
                    codes.INTERNAL_ERROR,
                    FailureKind.INVALID_INPUT,
                )
            )
        try:
            engine = embedder if embedder is not None else get_embedder()
            with timed("chat.embedding"):
                vector = engine.embed_query(query)  # no transaction is open here (D11)
            with timed("chat.retrieval") as counts:
                with db.begin():
                    chunks = retrieve_chunks(
                        db,
                        owner_id=owner_id,
                        query_vector=vector,
                        embedding_id=engine.embedding_id,
                        top_k=TOP_K,
                    )
                    counts["chunk_count"] = len(chunks)
                    # Without hybrid answers, general only for an owner with no document at
                    # all: one that cannot be searched yet (or any more) still means
                    # no_context. With them (CP2), nothing retrieved is enough. Retrieved
                    # chunks never come here: the prompt tells the model to ignore the ones
                    # that do not help. Ownership is asked only when it decides the answer.
                    general = (
                        settings.general_answers_enabled
                        and not chunks
                        and (
                            settings.hybrid_answers_enabled
                            or not _owner_has_documents(db, owner_id)
                        )
                    )
            with timed("chat.prompt_build") as counts:
                if general:
                    prompt = build_general_prompt(query)
                elif settings.answer_tags_enabled:
                    prompt = build_prompt(
                        query, chunks, prompt_version=_TAGGED_PROMPT_VERSION
                    )
                elif settings.hybrid_answers_enabled:
                    prompt = _hybrid_or_document_prompt(request_id, query, chunks)
                else:
                    prompt = build_prompt(query, chunks)
                counts["reservation_tokens"] = getattr(prompt, "reservation_tokens", None)
        except NoUsableContextError:
            return done(
                _fail_without_attempt(db, owner_id, request_id, codes.NO_CONTEXT)
            )
        # EmbeddingInputTooLongError is the one embedder error that is the caller's doing (an over-long
        # question, rejected and never truncated). The base EmbeddingInputError means a non-str was
        # passed, which this module never does, so it is a bug and falls through to UNEXPECTED.
        except (
            PromptBuildError,
            RetrievalRequestError,
            EmbeddingInputTooLongError,
        ) as exc:
            logger.warning(
                "chat pipeline request_id=%s invalid input %s",
                request_id,
                type(exc).__name__,
            )
            return done(
                _fail_without_attempt(
                    db,
                    owner_id,
                    request_id,
                    codes.INTERNAL_ERROR,
                    FailureKind.INVALID_INPUT,
                )
            )
        except Exception as exc:  # noqa: BLE001 - settle, never leak
            _rollback_if_open(db)
            logger.error(
                "chat pipeline request_id=%s unexpected %s",
                request_id,
                type(exc).__name__,
            )
            return done(
                _fail_without_attempt(
                    db,
                    owner_id,
                    request_id,
                    codes.INTERNAL_ERROR,
                    FailureKind.UNEXPECTED,
                )
            )
        if history is not None:
            prompt = _with_history(db, owner_id, request_id, prompt, history)
        return {"route": "start", "prompt": prompt, "general": general}

    def start(state: _State) -> dict[str, Any]:
        prompt = state["prompt"]
        with timed("chat.quota_reservation"):
            started = start_attempt(
                db,
                owner_id,
                request_id,
                reserved_tokens=prompt.reservation_tokens,
                daily_limit_tokens=settings.daily_token_limit,
                lease_seconds=LEASE_SECONDS,
            )
        outcome = started.outcome
        if outcome is AttemptStartOutcome.STARTED:
            return {"route": "mark_started", "attempt_id": started.attempt_id}
        if outcome is AttemptStartOutcome.QUOTA_EXCEEDED:
            return done(
                _fail_without_attempt(db, owner_id, request_id, codes.QUOTA_EXCEEDED)
            )
        if outcome is AttemptStartOutcome.RETRY_LIMIT_REACHED:
            return done(
                _fail_without_attempt(
                    db, owner_id, request_id, codes.PROVIDER_RATE_LIMITED
                )
            )
        if outcome is AttemptStartOutcome.REQUEST_CEILING_EXCEEDED:
            # Unreachable with valid reservations; fail closed, never call the provider.
            return done(
                _fail_without_attempt(
                    db,
                    owner_id,
                    request_id,
                    codes.INTERNAL_ERROR,
                    FailureKind.UNEXPECTED,
                )
            )
        if outcome is AttemptStartOutcome.ATTEMPT_ALREADY_RUNNING:
            return done(PipelineResult(PipelineOutcome.IN_PROGRESS_ELSEWHERE))
        if outcome is AttemptStartOutcome.GENERATION_ALREADY_ATTEMPTED:
            # R2 already ran at entry (or the attempt settled since): R3 + R4 only.
            mapped = _recovery_to_result(
                finalize_after_terminal_attempt(db, owner_id, request_id)
            )
            return done(
                mapped
                if mapped is not None
                else PipelineResult(PipelineOutcome.INCONSISTENT)
            )
        if outcome is AttemptStartOutcome.REQUEST_NOT_FOUND:
            return done(PipelineResult(PipelineOutcome.NOT_FOUND))
        return done(_stored_replay(db, owner_id, request_id))  # REQUEST_NOT_IN_PROGRESS

    def mark_started(state: _State) -> dict[str, Any]:
        attempt_id = state["attempt_id"]
        try:
            with timed("chat.persist.mark_started"):
                marked = mark_llm_started(db, attempt_id)
        except Exception as exc:  # noqa: BLE001 - settle, never leak
            _rollback_if_open(db)
            logger.error(
                "chat pipeline request_id=%s mark_started %s",
                request_id,
                type(exc).__name__,
            )
            return done(_abort_before_call(attempt_id))
        if marked is TransitionOutcome.APPLIED:
            return {"route": "generate"}
        return done(_stopped(f"mark_started={marked.value}"))

    def _abort_before_call(attempt_id: int) -> PipelineResult:
        # Only a still-unstarted attempt can be failed here. Otherwise leave it to lease expiry.
        with timed("chat.persist.fail_before_call"):
            failed_before = fail_before_call(db, attempt_id, codes.INTERNAL_ERROR)
        if failed_before is TransitionOutcome.APPLIED:
            return _fail_without_attempt(
                db, owner_id, request_id, codes.INTERNAL_ERROR, FailureKind.UNEXPECTED
            )
        return _stopped("abort_before_call")

    def _stopped(why: str) -> PipelineResult:
        logger.warning("chat pipeline request_id=%s stopped %s", request_id, why)
        return PipelineResult(PipelineOutcome.STOPPED)

    def generate(state: _State) -> dict[str, Any]:
        prompt = state["prompt"]
        try:
            with timed("chat.llm_invocation"):
                result = provider.generate(prompt.system_message, prompt.user_message)
        except Exception as exc:  # noqa: BLE001 - settle, never leak
            # Uncertain: the call may have been billed. Reservation stays charged.
            logger.error(
                "chat pipeline request_id=%s provider raised %s",
                request_id,
                type(exc).__name__,
            )
            _rollback_if_open(db)
            return done(
                _fail_after_generation(
                    db, owner_id, request_id, state["attempt_id"], codes.INTERNAL_ERROR
                )
            )
        return {"route": "settle", "provider_result": result}

    def settle(state: _State) -> dict[str, Any]:
        result = state["provider_result"]
        attempt_id = state["attempt_id"]
        action = settlement_action(result)
        if action is SettlementAction.PUBLISH:
            return done(_publish(state))
        if action in (
            SettlementAction.FAIL_WITH_USAGE,
            SettlementAction.MARK_UNCERTAIN,
        ):
            return done(
                _fail_after_generation(
                    db, owner_id, request_id, attempt_id, result.error_code, result
                )
            )
        if action is SettlementAction.MARK_REJECTED:
            with timed("chat.persist.reject"):
                rejected = reject_and_fail_request(
                    db, owner_id, request_id, attempt_id, result.error_code
                )
            if rejected.outcome is RejectOutcome.REJECTED:
                return done(
                    PipelineResult(PipelineOutcome.FAILED, error_code=result.error_code)
                )
            if rejected.outcome is RejectOutcome.ALREADY_FINALIZED:
                return done(_stored_replay(db, owner_id, request_id))
            return done(_stopped(f"reject={rejected.outcome.value}"))
        # MARK_RATE_LIMITED
        with timed("chat.persist.mark_rate_limited"):
            marked = mark_rate_limited(db, attempt_id, codes.PROVIDER_RATE_LIMITED)
        if marked is not TransitionOutcome.APPLIED:
            return done(_stopped(f"rate_limited={marked.value}"))
        if state.get("retried") or result.retry_after_ms is None:
            return done(
                _fail_without_attempt(
                    db, owner_id, request_id, codes.PROVIDER_RATE_LIMITED
                )
            )
        with timed("chat.rate_limit_wait"):
            sleep(result.retry_after_ms / 1000)  # no transaction open, no attempt running
        return {"route": "start", "retried": True}

    def _publish(state: _State) -> PipelineResult:
        result = state["provider_result"]
        prompt = state["prompt"]
        attempt_id = state["attempt_id"]
        parsed = attribution = None
        try:
            with timed("chat.citation_validation"):
                if settings.answer_tags_enabled:
                    parsed = parse_tagged_answer(result.content)
                    resolved = resolve_citations(parsed.text, prompt.sources)
                    attribution = attribute_answer(
                        parsed,
                        citation_count=len(resolved.citations),
                        invalid_marker_count=resolved.invalid_marker_count,
                    )
                else:
                    resolved = resolve_citations(result.content, prompt.sources)
                    if state.get("general"):
                        # The server knows no document text was sent; the model is not asked.
                        attribution = Attribution(
                            AnswerSource.GENERAL, answer_format=_SERVER_ANSWER_FORMAT
                        )
        except Exception as exc:  # noqa: BLE001 - settle, never leak
            logger.error(
                "chat pipeline request_id=%s citations %s",
                request_id,
                type(exc).__name__,
            )
            return _fail_after_generation(
                db, owner_id, request_id, attempt_id, codes.INTERNAL_ERROR, result
            )
        # Tags on and no usable envelope: nothing is published, so no raw tag reaches a user.
        if parsed is not None and parsed.issue in ENVELOPE_FAILURES:
            logger.warning(
                "chat pipeline request_id=%s envelope_issue=%s",
                request_id,
                parsed.issue.value,
            )
            return _fail_after_generation(
                db, owner_id, request_id, attempt_id, codes.INVALID_RESPONSE, result
            )
        if resolved.invalid_marker_count:
            # A syntactic count only: not a measure of grounding or hallucination.
            logger.warning(
                "chat pipeline request_id=%s invalid_citation_markers=%d",
                request_id,
                resolved.invalid_marker_count,
            )
        if resolved.only_invalid_markers or not _is_storable(resolved.text):
            return _fail_after_generation(
                db, owner_id, request_id, attempt_id, codes.INVALID_RESPONSE, result
            )
        usage = result.usage
        # Passed only when there is one: without tags the call is exactly what it was.
        tagged = {} if attribution is None else {"attribution": attribution}
        try:
            with timed("chat.persist.publish"):
                published = publish_success(
                    db,
                    owner_id,
                    request_id,
                    attempt_id,
                    user_content=question,
                    assistant_content=resolved.text,
                    prompt_tokens=usage.prompt_tokens if usage is not None else None,
                    completion_tokens=usage.completion_tokens
                    if usage is not None
                    else None,
                    citations=resolved.citations,
                    retrieved_chunks=tuple(source.chunk for source in prompt.sources),
                    **tagged,
                )
        except Exception as exc:  # noqa: BLE001 - settle, never leak
            _rollback_if_open(db)
            logger.error(
                "chat pipeline request_id=%s publish %s", request_id, type(exc).__name__
            )
            return _fail_after_generation(
                db, owner_id, request_id, attempt_id, codes.INTERNAL_ERROR, result
            )
        outcome = published.outcome
        if outcome is PublishOutcome.PUBLISHED:
            logger.info("chat pipeline request_id=%s answered", request_id)
            if attribution is not None:
                issue = attribution.attribution_issue
                logger.info(
                    "chat pipeline request_id=%s answer_source=%s attribution_issue=%s",
                    request_id,
                    attribution.answer_source.value,
                    None if issue is None else issue.value,
                )
            return PipelineResult(PipelineOutcome.ANSWERED, published=published)
        if outcome is PublishOutcome.ALREADY_SUCCEEDED:
            return _stored_replay(db, owner_id, request_id)
        if outcome is PublishOutcome.REQUEST_FAILED:
            return _stored_replay(db, owner_id, request_id)
        if outcome is PublishOutcome.INVALID_CITATIONS:
            return _fail_after_generation(
                db, owner_id, request_id, attempt_id, codes.INVALID_RESPONSE, result
            )
        if outcome is PublishOutcome.CONVERSATION_NOT_FOUND:
            return _fail_after_generation(
                db,
                owner_id,
                request_id,
                attempt_id,
                codes.CONVERSATION_NOT_FOUND,
                result,
            )
        # REQUEST_NOT_FOUND, NOT_RUNNING, LEASE_EXPIRED, WRONG_PHASE: stop, never re-generate.
        return _stopped(f"publish={outcome.value}")

    nodes: dict[str, _Node] = {
        "recover": recover,
        "prepare": prepare,
        "start": start,
        "mark_started": mark_started,
        "generate": generate,
        "settle": settle,
    }
    if contextualizer is not None:
        nodes["contextualize"] = contextualize
    graph = StateGraph(_State)
    for name, node in nodes.items():
        graph.add_node(name, node)
    graph.add_edge(START, "recover")
    targets = {**{name: name for name in nodes}, "end": END}
    for name in nodes:
        graph.add_conditional_edges(name, lambda state: state["route"], targets)
    with chat_request_context(request_id), timed("chat.graph_execution"):
        with timed("chat.graph_compile"):
            compiled = graph.compile()
        final = compiled.invoke({"retried": False})
    return final["result"]
