"""Read-side queries for conversations, messages and citations (C10.1).

Ownership lives only on ``conversations.owner_id``. Messages and citations carry no owner, so
every function here is scoped to ``owner_id`` through the conversation, and a conversation that
is missing, owned by someone else, or whose id cannot exist is reported the same way (None or
False), so a caller cannot tell the cases apart.

Only ``get_citation_source`` reads document text (C10.2a), for one citation's own document.
Everything else reads ``message_citations`` alone and nothing joins ``documents``.
"""

from dataclasses import dataclass

from sqlalchemy import delete, select
from sqlalchemy.orm import Session

from app.models.conversation import Conversation
from app.models.document import Document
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


def get_message_pair_with_citations(
    db: Session,
    conversation_id: int,
    user_message_id: int,
    assistant_message_id: int,
    owner_id: int,
) -> (
    tuple[tuple[Message, list[MessageCitation]], tuple[Message, list[MessageCitation]]]
    | None
):
    """The user and assistant message of one answered request, each with its citations (C10.4).

    None unless BOTH messages exist in this conversation, the conversation is the owner's, and
    the roles are the expected ones (user, assistant). A conversation deleted after the answer
    was published, a missing message and a foreign owner are one outcome. Two queries: the two
    messages through the ownership chain, then every citation of both at once.
    """
    ids = (conversation_id, user_message_id, assistant_message_id)
    if not all(_can_exist(i) for i in ids) or user_message_id == assistant_message_id:
        return None
    messages = {
        m.id: m
        for m in db.scalars(
            select(Message)
            .join(Conversation, Conversation.id == Message.conversation_id)
            .where(
                Message.id.in_([user_message_id, assistant_message_id]),
                Message.conversation_id == conversation_id,
                Conversation.owner_id == owner_id,
            )
        ).all()
    }
    user = messages.get(user_message_id)
    assistant = messages.get(assistant_message_id)
    if user is None or assistant is None:
        return None
    if user.role != "user" or assistant.role != "assistant":
        return None
    by_message: dict[int, list[MessageCitation]] = {m.id: [] for m in messages.values()}
    for citation in db.scalars(
        select(MessageCitation)
        .where(MessageCitation.message_id.in_(list(by_message)))
        .order_by(MessageCitation.message_id.asc(), MessageCitation.ordinal.asc())
    ).all():
        by_message[citation.message_id].append(citation)
    return (user, by_message[user.id]), (assistant, by_message[assistant.id])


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


@dataclass(frozen=True, slots=True)
class CitationSource:
    """A citation's stored snapshot plus its document, if the owner still has it.

    ``document_found`` is False when the document is missing or not the owner's (the two are
    deliberately indistinguishable). ``extracted_text`` is None when it is not stored.
    """

    ordinal: int
    marker: int
    document_id: int
    chunk_index: int
    start_offset: int
    end_offset: int
    page_start: int | None
    page_end: int | None
    span_sha256: str
    source_version: int
    source_sha256: str
    document_found: bool
    filename: str | None
    extracted_text: str | None


def get_citation_source(
    db: Session, conversation_id: int, message_id: int, ordinal: int, owner_id: int
) -> CitationSource | None:
    """The citation addressed by (conversation, message, ordinal) and its document text.

    None means the conversation is not the owner's, the message is not in it, or the citation
    does not exist: one outcome for all three. The ids come from the path, never an offset or
    a document id. Two queries: the citation through the ownership chain, then the cited
    document (id, filename, extracted_text only) filtered on the same owner. The citation does
    not depend on ``chunk_id``, so it stays addressable after the chunk is gone.
    """
    if not all(_can_exist(value) for value in (conversation_id, message_id, ordinal)):
        return None
    citation = db.execute(
        select(
            MessageCitation.ordinal,
            MessageCitation.marker,
            MessageCitation.document_id,
            MessageCitation.chunk_index,
            MessageCitation.start_offset,
            MessageCitation.end_offset,
            MessageCitation.page_start,
            MessageCitation.page_end,
            MessageCitation.span_sha256,
            MessageCitation.source_version,
            MessageCitation.source_sha256,
        )
        .select_from(Conversation)
        .join(Message, Message.conversation_id == Conversation.id)
        .join(MessageCitation, MessageCitation.message_id == Message.id)
        .where(
            Conversation.id == conversation_id,
            Conversation.owner_id == owner_id,
            Message.id == message_id,
            MessageCitation.ordinal == ordinal,
        )
    ).first()
    if citation is None:
        return None
    document = db.execute(
        select(Document.id, Document.filename, Document.extracted_text).where(
            Document.id == citation.document_id, Document.owner_id == owner_id
        )
    ).first()
    return CitationSource(
        **citation._asdict(),
        document_found=document is not None,
        filename=None if document is None else document.filename,
        extracted_text=None if document is None else document.extracted_text,
    )
