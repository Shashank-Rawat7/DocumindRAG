from datetime import datetime
from typing import Literal, Optional

from pydantic import BaseModel, ConfigDict


class ConversationResponse(BaseModel):
    """One conversation. No owner, no messages: ownership is the caller's own by construction."""

    model_config = ConfigDict(from_attributes=True)

    id: int
    title: Optional[str]
    created_at: datetime
    updated_at: datetime


class CitationResponse(BaseModel):
    """One persisted citation of an assistant message, exactly as stored when it was published.

    Every field is a column of message_citations (the snapshot). Nothing is looked up in the
    current chunks or documents, and no document text is included.
    """

    model_config = ConfigDict(from_attributes=True)

    ordinal: int
    marker: int
    document_id: int
    chunk_index: int
    start_offset: int
    end_offset: int
    page_start: Optional[int]
    page_end: Optional[int]
    span_sha256: str
    source_version: int
    source_sha256: str


class MessageResponse(BaseModel):
    """One message with its citations (ordinal order; empty for user messages)."""

    model_config = ConfigDict(from_attributes=True)

    id: int
    seq: int
    role: str
    content: str
    created_at: datetime
    citations: list[CitationResponse]


class CitationSpanResponse(BaseModel):
    """The verified source text of one persisted citation (C10.2a).

    Every field but ``filename`` and ``text`` is the citation's stored snapshot, and
    ``source_version`` is provenance only. ``text`` is returned only after the whole source
    and the span both matched their stored SHA-256, so ``verified`` is always true.
    """

    document_id: int
    filename: str
    ordinal: int
    marker: int
    chunk_index: int
    start_offset: int
    end_offset: int
    page_start: Optional[int]
    page_end: Optional[int]
    source_version: int
    span_sha256: str
    text: str
    verified: Literal[True]
