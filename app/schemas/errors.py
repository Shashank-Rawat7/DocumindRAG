"""Error bodies as published in OpenAPI (M1.3).

These models are documentation only. No route validates or serializes an error with them: the
runtime bodies are produced by ``HTTPException`` (``{"detail": "<text>"}``) and by SlowAPI's
handler (``{"error": "Rate limit exceeded: <limit>"}``), exactly as before.
"""

from pydantic import BaseModel, RootModel


class ErrorDetail(BaseModel):
    """``HTTPException`` body: a fixed public text."""

    detail: str


class RateLimitError(BaseModel):
    """SlowAPI's 429 body, for example ``Rate limit exceeded: 5 per 1 minute``."""

    error: str


class AskRateLimitedResponse(RootModel[ErrorDetail | RateLimitError]):
    """POST /ask has two different 429 bodies.

    ``{"detail": ...}`` is the stored daily token quota failure and ``{"error": ...}`` is the
    per-IP SlowAPI limit.
    """
