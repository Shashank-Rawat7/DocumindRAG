"""POST /api/v1/ask: answer one question from the caller's documents (C10.4).

The endpoint is thin glue. Everything else already exists and is reused unchanged:

    C10.3 dependencies   authentication, body and question validation, conversation ownership,
                         Idempotency-Key, readiness, embedder, per-request provider
    register_request     the idempotency record (one INSERT ... ON CONFLICT, own transaction)
    run_chat_pipeline    recovery, quota, retrieval, generation, publication (C9)
    chat_errors          the fixed public status and text of every failure

Flow: fingerprint -> register -> pipeline -> map -> read the persisted messages back.

``KEY_REUSED_DIFFERENT_REQUEST`` is answered 409 at once. ``IN_PROGRESS_REPLAY`` is NOT: the
pipeline runs for it, because every pipeline entry starts with recovery. A request left
``in_progress`` by a crashed worker is finalized (or retried) there; a live attempt comes back
as ``IN_PROGRESS_ELSEWHERE`` and only then becomes the 409. Answering 409 straight from the
registration outcome would leave a crashed request returning 409 for its key forever.

The answer text and citations are never part of a pipeline result; they are read back from the
``messages`` and ``message_citations`` rows by the ids the result carries, scoped to the
authenticated owner through the conversation. A succeeded request whose conversation was
deleted afterwards has no resolvable pointers: that is the neutral 404.

Transactions: the C10.3 dependencies leave the session with none open; ``register_request`` and
``run_chat_pipeline`` each manage their own and leave none open; the read-back is the only
thing that begins a transaction afterwards and the request session's teardown closes it.

The pipeline is blocking, so this is a plain ``def`` (run in FastAPI's thread pool). A provider
429 with a usable retry-after can keep the worker for up to 15 seconds inside the pipeline.
"""

import logging

from fastapi import APIRouter, Depends, HTTPException, Request
from sqlalchemy.orm import Session

from app.api.chat_deps import (
    AskContext,
    chat_embedder,
    chat_provider,
    owned_ask,
    ready_settings,
    request_idempotency_key,
)
from app.api.chat_errors import (
    NOT_FOUND,
    HttpMapping,
    map_pipeline_outcome,
    map_registration_outcome,
)
from app.api.openapi_responses import ASK
from app.core.chat_config import ChatSettings
from app.core.database import get_db
from app.core.rate_limit import limiter
from app.crud.conversation import get_message_pair_with_citations
from app.models.message import Message
from app.models.message_citation import MessageCitation
from app.rag.chat_idempotency import canonical_request_sha256
from app.rag.chat_pipeline import PipelineOutcome, run_chat_pipeline
from app.rag.chat_provider import ChatProvider
from app.rag.chat_request_registration import RegistrationOutcome, register_request
from app.rag.embedder import Embedder
from app.schemas.chat import AskAnsweredResponse, AskNoAnswerResponse, AskResponse
from app.schemas.conversation import CitationResponse, MessageResponse

logger = logging.getLogger("documind")

router = APIRouter()

# The request fingerprint: stable on purpose. v1 has no client options, and server-side
# settings (model, limits) are deliberately not part of it, so a retry after a deploy still
# matches its key.
FINGERPRINT_OPERATION = "chat.ask"

_REPLAYED = frozenset(
    {PipelineOutcome.REPLAYED_SUCCESS, PipelineOutcome.REPLAYED_FAILURE}
)


def _error(mapping: HttpMapping) -> HTTPException:
    return HTTPException(status_code=mapping.status_code, detail=mapping.detail)


def _message_response(
    message: Message, citations: list[MessageCitation]
) -> MessageResponse:
    return MessageResponse(
        id=message.id,
        seq=message.seq,
        role=message.role,
        content=message.content,
        created_at=message.created_at,
        citations=[CitationResponse.model_validate(c) for c in citations],
    )


@router.post("/ask", response_model=AskResponse, responses=ASK)
@limiter.limit("5/minute")
def ask(
    request: Request,
    ctx: AskContext = Depends(owned_ask),  # noqa: B008
    key: str = Depends(request_idempotency_key),
    settings: ChatSettings = Depends(ready_settings),  # noqa: B008
    embedder: Embedder = Depends(chat_embedder),  # noqa: B008
    provider: ChatProvider = Depends(chat_provider),  # noqa: B008
    db: Session = Depends(get_db),  # noqa: B008
):
    """Answer a question, replay a finished request, or report why there is no answer.

    200 ``answered`` (new or replayed) with both persisted messages and their citations;
    200 ``no_answer`` when nothing relevant was found; otherwise the fixed error of
    ``app/api/chat_errors.py`` (404, 409, 429, 500, 502, 503, 504).
    """
    registered = register_request(
        db,
        ctx.owner_id,
        key,
        canonical_request_sha256(
            FINGERPRINT_OPERATION, ctx.conversation_id, ctx.question, {}
        ),
        conversation_id=ctx.conversation_id,
    )
    if registered.outcome is not RegistrationOutcome.IN_PROGRESS_REPLAY:
        refused = map_registration_outcome(registered.outcome)
        if refused is not None:
            raise _error(refused)

    result = run_chat_pipeline(
        db,
        owner_id=ctx.owner_id,
        request_id=registered.request_id,
        question=ctx.question,
        provider=provider,
        settings=settings,
        embedder=embedder,
    )
    replayed = result.outcome in _REPLAYED
    mapping = map_pipeline_outcome(result.outcome, result.error_code)
    if mapping is not None:
        if mapping.no_answer:
            # No message exists. A new conversation is created only with a published answer,
            # so ``ctx.conversation_id`` is the existing conversation or None.
            return AskNoAnswerResponse(
                status="no_answer",
                replayed=replayed,
                conversation_id=ctx.conversation_id,
                detail=mapping.detail,
            )
        raise _error(mapping)

    stored = (
        result.published
        if result.outcome is PipelineOutcome.ANSWERED
        else result.request
    )
    pair = None
    if stored is not None and None not in (
        stored.conversation_id,
        stored.user_message_id,
        stored.assistant_message_id,
    ):
        pair = get_message_pair_with_citations(
            db,
            stored.conversation_id,
            stored.user_message_id,
            stored.assistant_message_id,
            owner_id=ctx.owner_id,
        )
    if pair is None:
        logger.warning(
            "chat ask request_id=%s outcome=%s: persisted messages not resolvable",
            registered.request_id,
            result.outcome.value,
        )
        raise _error(NOT_FOUND)
    (user, user_citations), (assistant, assistant_citations) = pair
    return AskAnsweredResponse(
        status="answered",
        replayed=replayed,
        conversation_id=stored.conversation_id,
        user_message=_message_response(user, user_citations),
        assistant_message=_message_response(assistant, assistant_citations),
    )
