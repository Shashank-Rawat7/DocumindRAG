import logging

from fastapi import APIRouter, Depends, HTTPException, Query, Request
from sqlalchemy.orm import Session

from app.api.openapi_responses import (
    CITATION_SPAN,
    CONVERSATION_COLLECTION,
    CONVERSATION_ITEM,
)
from app.core.database import get_db
from app.core.deps import get_current_user
from app.core.rate_limit import limiter
from app.crud import conversation as crud
from app.models.user import User
from app.rag.citation_span import (
    CitationIntegrityError,
    SourceChangedError,
    verify_citation_span,
)
from app.schemas.conversation import (
    CitationResponse,
    CitationSpanResponse,
    ConversationResponse,
    MessageResponse,
)

logger = logging.getLogger("documind")

router = APIRouter()

# One body for every "not yours or not there" case, so the two cannot be told apart.
_NOT_FOUND = "Conversation not found"

# The citation span endpoint: one neutral 404 for conversation, message and citation, and
# fixed codes for the rest. None of them carries source text, a span or a hash.
_SPAN_NOT_FOUND = "Not found"
_SPAN_DOCUMENT_GONE = "document_unavailable"
_SPAN_SOURCE_UNAVAILABLE = "source_unavailable"
_SPAN_SOURCE_CHANGED = "source_changed"
_SPAN_INTEGRITY = "citation_integrity_error"


@router.get(
    "/conversations",
    response_model=list[ConversationResponse],
    responses=CONVERSATION_COLLECTION,
)
def list_conversations(
    skip: int = Query(0, ge=0),
    limit: int = Query(20, ge=1, le=100),
    db: Session = Depends(get_db),
    current_user: User = Depends(get_current_user),
):
    return crud.list_conversations(db, owner_id=current_user.id, skip=skip, limit=limit)


@router.get(
    "/conversations/{conversation_id}",
    response_model=ConversationResponse,
    responses=CONVERSATION_ITEM,
)
def get_conversation(
    conversation_id: int,
    db: Session = Depends(get_db),
    current_user: User = Depends(get_current_user),
):
    conversation = crud.get_conversation(db, conversation_id, owner_id=current_user.id)
    if conversation is None:
        raise HTTPException(status_code=404, detail=_NOT_FOUND)
    return conversation


@router.get(
    "/conversations/{conversation_id}/messages",
    response_model=list[MessageResponse],
    responses=CONVERSATION_ITEM,
)
def list_messages(
    conversation_id: int,
    skip: int = Query(0, ge=0),
    limit: int = Query(20, ge=1, le=100),
    db: Session = Depends(get_db),
    current_user: User = Depends(get_current_user),
):
    page = crud.get_messages_with_citations(
        db, conversation_id, owner_id=current_user.id, skip=skip, limit=limit
    )
    if page is None:
        raise HTTPException(status_code=404, detail=_NOT_FOUND)
    return [
        MessageResponse(
            id=message.id,
            seq=message.seq,
            role=message.role,
            content=message.content,
            created_at=message.created_at,
            citations=[CitationResponse.model_validate(c) for c in citations],
        )
        for message, citations in page
    ]


@router.delete(
    "/conversations/{conversation_id}",
    status_code=204,
    responses=CONVERSATION_ITEM,
)
def delete_conversation(
    conversation_id: int,
    db: Session = Depends(get_db),
    current_user: User = Depends(get_current_user),
):
    if not crud.delete_conversation(db, conversation_id, owner_id=current_user.id):
        raise HTTPException(status_code=404, detail=_NOT_FOUND)


@router.get(
    "/conversations/{conversation_id}/messages/{message_id}/citations/{ordinal}/span",
    response_model=CitationSpanResponse,
    responses=CITATION_SPAN,
)
@limiter.limit("30/minute")
def get_citation_span(
    request: Request,
    conversation_id: int,
    message_id: int,
    ordinal: int,
    db: Session = Depends(get_db),
    current_user: User = Depends(get_current_user),
):
    """The exact source text of one persisted citation, after the integrity checks.

    404 not the caller's or not there; 410 the source document is gone (or not theirs);
    409 its text is missing or no longer matches the citation; 500 the snapshot itself does
    not verify. Failures are logged with ids and a reason code only.
    """
    source = crud.get_citation_source(
        db, conversation_id, message_id, ordinal, owner_id=current_user.id
    )
    if source is None:
        raise HTTPException(status_code=404, detail=_SPAN_NOT_FOUND)
    if not source.document_found:
        raise HTTPException(status_code=410, detail=_SPAN_DOCUMENT_GONE)
    if source.extracted_text is None:
        raise HTTPException(status_code=409, detail=_SPAN_SOURCE_UNAVAILABLE)
    try:
        text = verify_citation_span(
            source.extracted_text,
            start_offset=source.start_offset,
            end_offset=source.end_offset,
            span_sha256=source.span_sha256,
            source_sha256=source.source_sha256,
        )
    except CitationIntegrityError as error:
        # ids and the fixed reason code only: no text, span, hash or traceback
        logger.error(
            "citation span rejected | conversation_id=%s message_id=%s ordinal=%s reason=%s",
            conversation_id,
            message_id,
            ordinal,
            error.reason,
        )
        if isinstance(error, SourceChangedError):
            raise HTTPException(status_code=409, detail=_SPAN_SOURCE_CHANGED) from None
        raise HTTPException(status_code=500, detail=_SPAN_INTEGRITY) from None
    return CitationSpanResponse(
        document_id=source.document_id,
        filename=source.filename,
        ordinal=source.ordinal,
        marker=source.marker,
        chunk_index=source.chunk_index,
        start_offset=source.start_offset,
        end_offset=source.end_offset,
        page_start=source.page_start,
        page_end=source.page_end,
        source_version=source.source_version,
        span_sha256=source.span_sha256,
        text=text,
        verified=True,
    )
