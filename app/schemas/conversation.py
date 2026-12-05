from datetime import datetime
from typing import Literal, Optional

from pydantic import BaseModel, ConfigDict, Field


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


class AnswerAttributionResponse(BaseModel):
    """How an assistant answer was attributed (CP5).

    This is not a measure of correctness or grounding. No value, including `documents`, shows
    that the cited passages support the answer.
    """

    source: Literal["documents", "general", "unknown", "unlabelled"] = Field(
        description=(
            "`documents`: the model reported that it answered from the documents, and the "
            "reply passed the format and citation-marker checks. `unknown`: the model "
            "reported that the documents could not answer, and the reply passed those "
            "checks. `unlabelled`: assigned by the server, not the model, when attribution "
            "could not be established (see `issue`). `general`: assigned by the server "
            "when no document text was sent to the model; produced only when general "
            "answers are enabled."
        )
    )
    issue: str | None = Field(
        description=(
            "A short code saying why the source is `unlabelled`, for example "
            "`invalid_citation`; null for every other source. Codes may be added."
        )
    )


class MessageResponse(BaseModel):
    """One message with its citations (ordinal order; empty for user messages)."""

    model_config = ConfigDict(from_attributes=True)

    id: int
    seq: int
    role: str
    content: str
    created_at: datetime
    citations: list[CitationResponse]
    attribution: AnswerAttributionResponse | None = Field(
        description=(
            "Null when no attribution was recorded: user messages, ordinary document "
            "answers generated without answer tags, and older answers. A general answer "
            "(no document text was sent to the model) is not tagged but is attributed by "
            "the server, with source `general`; such answers are produced only when "
            "general answers are enabled. Not evidence of grounding."
        )
    )


def message_response(message, citations) -> MessageResponse:
    """The one way a stored message and its citation rows become a response.

    Used by POST /ask (new and replayed answers) and by the conversation history. The
    attribution comes only from the stored columns, never from the content. ``answer_format``
    is internal and not returned.
    """
    attribution = None
    if message.answer_source is not None:
        attribution = AnswerAttributionResponse(
            source=message.answer_source, issue=message.attribution_issue
        )
    return MessageResponse(
        id=message.id,
        seq=message.seq,
        role=message.role,
        content=message.content,
        created_at=message.created_at,
        citations=[CitationResponse.model_validate(c) for c in citations],
        attribution=attribution,
    )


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
