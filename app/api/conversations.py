from fastapi import APIRouter, Depends, HTTPException, Query
from sqlalchemy.orm import Session

from app.core.database import get_db
from app.core.deps import get_current_user
from app.crud import conversation as crud
from app.models.user import User
from app.schemas.conversation import (
    CitationResponse,
    ConversationResponse,
    MessageResponse,
)

router = APIRouter()

# One body for every "not yours or not there" case, so the two cannot be told apart.
_NOT_FOUND = "Conversation not found"


@router.get("/conversations", response_model=list[ConversationResponse])
def list_conversations(
    skip: int = Query(0, ge=0),
    limit: int = Query(20, ge=1, le=100),
    db: Session = Depends(get_db),
    current_user: User = Depends(get_current_user),
):
    return crud.list_conversations(db, owner_id=current_user.id, skip=skip, limit=limit)


@router.get("/conversations/{conversation_id}", response_model=ConversationResponse)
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


@router.delete("/conversations/{conversation_id}", status_code=204)
def delete_conversation(
    conversation_id: int,
    db: Session = Depends(get_db),
    current_user: User = Depends(get_current_user),
):
    if not crud.delete_conversation(db, conversation_id, owner_id=current_user.id):
        raise HTTPException(status_code=404, detail=_NOT_FOUND)
