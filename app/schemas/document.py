from pydantic import BaseModel, Field, ConfigDict
from datetime import datetime
from typing import Optional


class DocumentUpdate(BaseModel):
    model_config = ConfigDict(str_strip_whitespace=True)
    filename: Optional[str] = Field(default=None, min_length=1, max_length=255)
    description: Optional[str] = Field(default=None, max_length=1000)


class DocumentResponse(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    id: int
    filename: str
    description: Optional[str]
    content_type: Optional[str] = None
    size_bytes: Optional[int] = None
    processing_status: Optional[str] = None
    processing_error: Optional[str] = None
    created_at: datetime
    searchable: bool = Field(
        description=(
            "True when text extraction is complete and a successfully published index "
            "exists for the current text and current embedding model. This is a readiness "
            "signal, not a guarantee of retrieval availability. It is false while "
            "re-indexing is queued, running, or failed, even though previously published "
            "chunks may still be searchable. Chunking-version compatibility is not checked."
        ),
    )
