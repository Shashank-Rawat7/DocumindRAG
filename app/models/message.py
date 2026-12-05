from sqlalchemy import CheckConstraint, Column, DateTime, ForeignKey, Integer, String, Text, UniqueConstraint
from sqlalchemy.orm import relationship
from sqlalchemy.sql import func

from app.core.database import Base


class Message(Base):
    """One persisted chat message (a user question or an assistant answer).

    Messages are written only after a request completes successfully, so there is
    no status column. seq orders messages inside a conversation independently of
    timestamps. Ownership is NOT stored here: always join to conversations and
    filter owner_id. Citations live in message_citations (C9.4b), written with the message.

    answer_source, answer_format and attribution_issue describe how an assistant answer was
    attributed. All three are NULL for user messages and for answers that are not attributed.
    There are two writers, both off while their activation locks in chat_config are False:
    - answer tags (CP5): format "tags-v1"; the source is the model's claim as checked by the
      server, or "unlabelled" with an attribution_issue;
    - general answers (CP3.1): format "server-v1"; the server alone assigns "general" because
      no document text was sent to the model.
    So a non-NULL answer_format does not mean the answer was tagged. No source is evidence that
    the documents support the answer.
    """

    __tablename__ = "messages"
    __table_args__ = (
        UniqueConstraint("conversation_id", "seq", name="uq_messages_conversation_id_seq"),
        CheckConstraint("seq >= 1", name="ck_messages_seq_positive"),
        CheckConstraint("role IN ('user', 'assistant')", name="ck_messages_role_valid"),
        CheckConstraint("length(trim(content)) > 0", name="ck_messages_content_not_blank"),
        CheckConstraint(
            "(answer_source IS NULL AND answer_format IS NULL AND attribution_issue IS NULL) "
            "OR (role = 'assistant' AND answer_source IS NOT NULL AND answer_format IS NOT NULL)",
            name="ck_messages_answer_metadata_consistent",
        ),
        CheckConstraint(
            "answer_source IS NULL "
            "OR (answer_source = 'unlabelled') = (attribution_issue IS NOT NULL)",
            name="ck_messages_attribution_issue_consistent",
        ),
        CheckConstraint(
            "answer_source IS NULL "
            "OR answer_source IN ('documents', 'general', 'unknown', 'unlabelled')",
            name="ck_messages_answer_source_valid",
        ),
    )

    id = Column(Integer, primary_key=True)
    conversation_id = Column(
        Integer,
        ForeignKey(
            "conversations.id",
            ondelete="CASCADE",
            name="fk_messages_conversation_id_conversations",
        ),
        nullable=False,
    )
    seq = Column(Integer, nullable=False)
    role = Column(String, nullable=False)
    content = Column(Text, nullable=False)
    answer_source = Column(String, nullable=True)
    answer_format = Column(String, nullable=True)
    attribution_issue = Column(String, nullable=True)
    created_at = Column(DateTime(timezone=True), server_default=func.now(), nullable=False)

    conversation = relationship("Conversation", back_populates="messages")
