"""Read-side queries for conversations, messages and citations (C10.1).

Ownership lives only on ``conversations.owner_id``. Messages and citations carry no owner, so
every function here is scoped to ``owner_id`` through the conversation, and a conversation that
is missing, owned by someone else, or whose id cannot exist is reported the same way (None or
False), so a caller cannot tell the cases apart.

None of these functions loads document text: citations are read from ``message_citations``
alone and nothing joins ``documents``.
"""

from sqlalchemy import delete, select
from sqlalchemy.orm import Session

from app.models.conversation import Conversation
from app.models.message import Message
from app.models.message_citation import MessageCitation

_INT32_MAX = 2_147_483_647  # the integer columns' range; a larger id cannot exist


def _can_exist(conversation_id: int) -> bool:
    """False for an id the integer primary key cannot hold (it would make PostgreSQL raise)."""
    return 1 <= conversation_id <= _INT32_MAX


def list_conversations(
    db: Session, owner_id: int, skip: int = 0, limit: int = 20
) -> list[Conversation]:
    """The owner's conversations, most recently updated first (id breaks ties)."""
    statement = (
        select(Conversation)
        .where(Conversation.owner_id == owner_id)
        .order_by(Conversation.updated_at.desc(), Conversation.id.desc())
        .offset(skip)
        .limit(limit)
    )
    return list(db.scalars(statement).all())


def get_conversation(
    db: Session, conversation_id: int, owner_id: int
) -> Conversation | None:
    if not _can_exist(conversation_id):
        return None
    return db.scalars(
        select(Conversation).where(
            Conversation.id == conversation_id, Conversation.owner_id == owner_id
        )
    ).first()


def get_messages_with_citations(
    db: Session, conversation_id: int, owner_id: int, skip: int = 0, limit: int = 20
) -> list[tuple[Message, list[MessageCitation]]] | None:
    """One page of the conversation's messages (seq ascending), each with its citations.

    None means the conversation is not the owner's (or does not exist). Two queries in all, not
    one per message: the page of messages, then every citation of those messages at once.
    """
    if get_conversation(db, conversation_id, owner_id) is None:
        return None
    messages = list(
        db.scalars(
            select(Message)
            .where(Message.conversation_id == conversation_id)
            .order_by(Message.seq.asc())
            .offset(skip)
            .limit(limit)
        ).all()
    )
    by_message: dict[int, list[MessageCitation]] = {m.id: [] for m in messages}
    if messages:
        citations = db.scalars(
            select(MessageCitation)
            .where(MessageCitation.message_id.in_(list(by_message)))
            .order_by(MessageCitation.message_id.asc(), MessageCitation.ordinal.asc())
        ).all()
        for citation in citations:
            by_message[citation.message_id].append(citation)
    return [(message, by_message[message.id]) for message in messages]


def delete_conversation(db: Session, conversation_id: int, owner_id: int) -> bool:
    """Delete the owner's conversation. True if a row was deleted.

    One DELETE whose WHERE holds the ownership test, so there is no check-then-delete gap.
    Messages and citations go with it through the database's ON DELETE CASCADE; chat_requests
    and chat_request_attempts stay, their conversation and message pointers set to NULL by the
    database. Nothing is deleted by hand.
    """
    if not _can_exist(conversation_id):
        return False
    result = db.execute(
        delete(Conversation)
        .where(Conversation.id == conversation_id, Conversation.owner_id == owner_id)
        .execution_options(synchronize_session=False)
    )
    db.commit()
    return result.rowcount == 1
