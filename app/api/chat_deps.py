"""FastAPI dependencies of the future chat ask endpoint (C10.3).

No route is registered here; C10.4 adds the POST endpoint and declares the dependencies below.
Their ORDER is the dependency graph, not the endpoint's parameter order: every step declares
the previous one as a dependency, so FastAPI cannot run a later step first, and a failure
raised by an earlier step means no later step ever runs.

    get_current_user        authentication; its query opens a transaction on the request session
      ask_request           body schema (AskRequest) and validate_question; captures owner_id
        owned_ask           transaction hand-off, then the owner-scoped conversation lookup
          request_idempotency_key   the Idempotency-Key header
            ready_settings          get_ready_chat_settings()
              chat_embedder         the lazy get_embedder() singleton (no model load here)
              chat_provider         one provider per request, closed in teardown
                request_contextualizer None unless contextualization is enabled; same provider
              request_history        None unless history is enabled and a conversation is given

FastAPI resolves a dependency's own sub-dependencies before it reports body-schema errors, so
authentication runs first: an unauthenticated caller gets 401 even with a malformed body, and
an authenticated one gets 422 before any ownership query, readiness check, provider or embedder.

Transaction hand-off. ``get_current_user`` reads through the request session, which autobegins
a transaction; ``register_request`` and ``run_chat_pipeline`` both refuse a session that has one
open. ``owned_ask`` therefore ends the authentication transaction (``end_read_transaction``),
runs the ownership SELECT inside its own ``with db.begin()`` block, and leaves the session with
no transaction. Everything needed later is copied into plain values (``AskContext``) BEFORE the
rollback: a rollback expires every loaded ORM instance, and touching one afterwards would start
a new transaction. The publish-time ownership check in C9 stays as the race backstop (a
conversation deleted after this precheck still fails as ``conversation_not_found``).

New conversations (``conversation_id`` is None) skip only the ownership SELECT.

Known limitation (C9 is not changed here): a question within the 2000-character limit that
exceeds 512 embedder tokens fails inside the pipeline as ``internal_error`` (HTTP 500); see
``app/api/chat_errors.py``.
"""

from __future__ import annotations

import logging
from collections.abc import Iterator
from dataclasses import dataclass
from typing import TYPE_CHECKING

from fastapi import Depends, Header, HTTPException
from pydantic import BaseModel, ConfigDict, StrictInt, StrictStr
from sqlalchemy.orm import Session

from app.api.chat_errors import CHAT_UNAVAILABLE, NOT_FOUND
from app.core.chat_config import ChatConfigError, ChatSettings
from app.core.chat_readiness import get_ready_chat_settings
from app.core.database import get_db
from app.core.deps import get_current_user
from app.crud.conversation import get_conversation
from app.models.user import User
from app.rag.chat_idempotency import IdempotencyKeyError, validate_idempotency_key
from app.rag.chat_provider import ChatProvider
from app.rag.chat_request_validation import QuestionValidationError, validate_question
from app.rag.embedder import Embedder, get_embedder

if TYPE_CHECKING:
    from app.rag.chat_pipeline import Contextualizer, HistoryReader

__all__ = [
    "AskContext",
    "AskRequest",
    "ChatSessionStateError",
    "ask_request",
    "chat_embedder",
    "chat_provider",
    "create_chat_provider",
    "end_read_transaction",
    "owned_ask",
    "owner_has_conversation",
    "ready_settings",
    "request_contextualizer",
    "request_history",
    "request_idempotency_key",
]

logger = logging.getLogger(__name__)


class ChatSessionStateError(RuntimeError):
    """The request session is in a state the hand-off must not change (a programming error)."""


class AskRequest(BaseModel):
    """The body of the ask request. Strict types and no unknown fields."""

    model_config = ConfigDict(extra="forbid")

    question: StrictStr
    conversation_id: StrictInt | None = None


@dataclass(frozen=True, slots=True)
class AskContext:
    """Plain values only: nothing here is an ORM object, so it stays usable after a rollback."""

    owner_id: int
    question: str
    conversation_id: int | None


def ask_request(
    body: AskRequest,
    current_user: User = Depends(get_current_user),  # noqa: B008
) -> AskContext:
    """Step 2: the body schema (FastAPI) and the C9.6 question rules.

    ``owner_id`` is copied out of the ORM user here, before the authentication transaction is
    ended. The error text is a fixed sentence from ``validate_question``; it never contains
    the question.
    """
    try:
        question = validate_question(body.question)
    except QuestionValidationError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from None
    return AskContext(
        owner_id=int(current_user.id),
        question=question,
        conversation_id=body.conversation_id,
    )


def end_read_transaction(db: Session) -> None:
    """Close the authentication read transaction without discarding anyone's work.

    Pending changes (new, modified or deleted objects) would be lost by a rollback, so their
    presence is an error and nothing is rolled back. With no transaction open there is nothing
    to do. Nothing is committed and nothing is expunged.
    """
    if db.new or db.dirty or db.deleted:
        raise ChatSessionStateError(
            "the request session has pending changes; refusing to roll them back"
        )
    if db.in_transaction():
        db.rollback()


def owner_has_conversation(db: Session, owner_id: int, conversation_id: int) -> bool:
    """The owner-scoped lookup, in its own transaction that is closed when this returns.

    Reuses ``get_conversation`` (missing, foreign and impossible ids all give None, so the
    caller cannot tell them apart). Only whether a row exists is kept; the ORM object is not.
    """
    with db.begin():
        return get_conversation(db, conversation_id, owner_id) is not None


def owned_ask(
    ctx: AskContext = Depends(ask_request),  # noqa: B008
    db: Session = Depends(get_db),  # noqa: B008
) -> AskContext:
    """Step 3: hand the session over, then check that the conversation is the caller's.

    A missing or foreign conversation is a neutral 404 before the idempotency key, readiness,
    provider or embedder are looked at. The session leaves this function with no transaction.
    """
    end_read_transaction(db)
    if ctx.conversation_id is not None and not owner_has_conversation(
        db, ctx.owner_id, ctx.conversation_id
    ):
        raise HTTPException(status_code=404, detail=NOT_FOUND.detail)
    if db.in_transaction():
        raise ChatSessionStateError(
            "a transaction is still open after the ownership check"
        )
    return ctx


def request_idempotency_key(
    _owned: AskContext = Depends(owned_ask),  # noqa: B008
    raw_key: str | None = Header(default=None, alias="Idempotency-Key"),
) -> str:
    """Step 4: the Idempotency-Key header, validated with the C8 rules (fixed messages)."""
    if raw_key is None:
        raise HTTPException(
            status_code=422, detail="the Idempotency-Key header is required"
        )
    try:
        return validate_idempotency_key(raw_key)
    except IdempotencyKeyError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from None


def ready_settings(_key: str = Depends(request_idempotency_key)) -> ChatSettings:
    """Step 5: validated chat settings, or a fixed 503 that names no variable and no value."""
    try:
        return get_ready_chat_settings()
    except ChatConfigError as exc:  # includes ChatTracingEnabledError
        logger.error("chat is not ready: %s", type(exc).__name__)
        raise HTTPException(status_code=503, detail=CHAT_UNAVAILABLE.detail) from None


def chat_embedder(_settings: ChatSettings = Depends(ready_settings)) -> Embedder:  # noqa: B008
    """Step 6: the process-wide lazy embedder. Resolving it does not load the model."""
    return get_embedder()


def create_chat_provider(settings: ChatSettings) -> ChatProvider:
    """Build the Groq provider (the import is lazy so importing this module stays cheap)."""
    from app.rag.chat_provider_groq import GroqChatProvider

    return GroqChatProvider(settings)


def chat_provider(
    settings: ChatSettings = Depends(ready_settings),  # noqa: B008
) -> Iterator[ChatProvider]:
    """Step 6: one provider per request, closed when the request is over.

    Built only after validation, ownership, the idempotency key and readiness succeeded. The
    ``finally`` closes it after a normal response and after an exception in the endpoint. A
    failing ``close`` is logged by class name and swallowed: cleanup must not change the
    outcome the client sees.
    """
    provider = create_chat_provider(settings)
    try:
        yield provider
    finally:
        close = getattr(provider, "close", None)
        if callable(close):
            try:
                close()
            except Exception as exc:  # noqa: BLE001 - cleanup never changes the response
                logger.error("chat provider close failed: %s", type(exc).__name__)


def request_contextualizer(
    settings: ChatSettings = Depends(ready_settings),  # noqa: B008
    provider: ChatProvider = Depends(chat_provider),  # noqa: B008
) -> Contextualizer | None:
    """Step 7: the question contextualizer, or None while contextualization is disabled.

    The step is imported only when enabled. It is given the request's own provider, the one
    that generates the answer (FastAPI resolves ``chat_provider`` once per request). Its
    activation checks are its own and are not caught here.
    """
    if settings.contextualization_enabled is not True:
        return None
    from app.rag.chat_contextualization_step import ContextualizationStep

    return ContextualizationStep(provider, settings)


def request_history(
    ctx: AskContext = Depends(owned_ask),  # noqa: B008
    settings: ChatSettings = Depends(ready_settings),  # noqa: B008
) -> HistoryReader | None:
    """Step 7: the history reader, or None while disabled or for a new conversation.

    The reader loads through ``load_recent_turns``, which selects only the conversation of the
    owner the pipeline passes, in its own transaction. A failure to read or format gives "".
    The history modules are imported only when enabled.
    """
    conversation_id = ctx.conversation_id
    if settings.history_enabled is not True or conversation_id is None:
        return None
    from app.rag.chat_history import HISTORY_TOKEN_BUDGET, load_recent_turns
    from app.rag.chat_history_prompt import read_and_format_history

    def read_history(db: Session, *, owner_id: int, token_budget: int) -> str:
        def read_turns():
            with db.begin():
                return load_recent_turns(
                    db, owner_id=owner_id, conversation_id=conversation_id
                )

        return read_and_format_history(
            read_turns,
            conversation_id=conversation_id,
            token_budget=min(token_budget, HISTORY_TOKEN_BUDGET),
        ).text

    return read_history
