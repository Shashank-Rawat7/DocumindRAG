"""Error responses published in OpenAPI (M1.3). Documentation only.

Each constant is passed as ``responses=`` to a route decorator. FastAPI does not validate or
serialize these entries, so they change nothing at runtime: they describe what the routes
already return. The texts name the fixed ``detail`` strings the handlers use.

422 is not listed here: FastAPI adds it to every route with parameters, and
``app.core.openapi_contract`` widens its schema to "list or string".
"""

from typing import Any

from app.schemas.errors import AskRateLimitedResponse, ErrorDetail, RateLimitError
from app.schemas.indexing import IndexingRequestResponse


def _response(description: str, model: Any = ErrorDetail) -> dict[str, Any]:
    return {"model": model, "description": description}


UNAUTHORIZED = _response(
    "Missing, invalid or expired bearer token, or the token's user no longer exists. "
    "`detail` is `Not authenticated`, `Invalid or expired token` or `User not found`. "
    "There is no refresh mechanism: after an expired or invalid token the client must "
    "authenticate again (log in to obtain a new access token) before retrying."
)
_RATE_LIMITED = _response(
    'Per-IP rate limit exceeded (SlowAPI). Body `{"error": "Rate limit exceeded: <limit>"}`. '
    "No `Retry-After` header is sent.",
    RateLimitError,
)
_INTERNAL = _response("Unexpected server error. `detail` is `Internal server error`.")

# --- auth

AUTH_REGISTER = {
    400: _response("`detail` is `Email already registered`."),
    429: _RATE_LIMITED,
}
AUTH_LOGIN = {
    401: _response("`detail` is `Incorrect email or password`."),
    429: _RATE_LIMITED,
}
AUTH_PROTECTED = {401: UNAUTHORIZED}

# --- documents

DOCUMENT_COLLECTION = {401: UNAUTHORIZED}
DOCUMENT_ITEM = {
    401: UNAUTHORIZED,
    404: _response("Missing or not the caller's. `detail` is `Document not found`."),
}
DOCUMENT_UPLOAD = {
    401: UNAUTHORIZED,
    413: _response("The file is over the size limit. `detail` is `File too large`."),
    415: _response(
        "The extension is not allowed. `detail` is `Unsupported file type`."
    ),
    429: _RATE_LIMITED,
    500: _INTERNAL,
}
DOCUMENT_DOWNLOAD = {
    401: UNAUTHORIZED,
    404: _response(
        "Missing, not the caller's, a metadata-only document, or the file is gone from "
        "disk. `detail` is `File not found`."
    ),
}

# --- indexing

INDEXING_STATUS = DOCUMENT_ITEM
INDEXING_REQUEST = {
    200: _response(
        "`outcome` is `already_indexed`: nothing was written.", IndexingRequestResponse
    ),
    202: _response(
        "`outcome` is `queued` or `already_running`.", IndexingRequestResponse
    ),
    401: UNAUTHORIZED,
    404: _response("Missing or not the caller's. `detail` is `Document not found`."),
    409: _response(
        "`detail` is `Text extraction has not finished yet`, `Text extraction failed for "
        "this document`, `This document has no extracted text` or `Indexing state changed; "
        "please retry`."
    ),
    429: _RATE_LIMITED,
    500: _INTERNAL,
}

# --- conversations

CONVERSATION_COLLECTION = {401: UNAUTHORIZED}
CONVERSATION_ITEM = {
    401: UNAUTHORIZED,
    404: _response(
        "Missing or not the caller's. `detail` is `Conversation not found`."
    ),
}
CITATION_SPAN = {
    401: UNAUTHORIZED,
    404: _response(
        "The conversation, message or citation is missing or not the caller's. `detail` is "
        "`Not found`."
    ),
    409: _response("`detail` is `source_unavailable` or `source_changed`."),
    410: _response("The source document is gone. `detail` is `document_unavailable`."),
    429: _RATE_LIMITED,
    500: _response(
        "The stored snapshot does not verify. `detail` is `citation_integrity_error`."
    ),
}

# --- chat

ASK = {
    401: UNAUTHORIZED,
    404: _response(
        "The conversation is missing or not the caller's, or a replayed answer's "
        "conversation was deleted. `detail` is `Not found`."
    ),
    409: _response(
        "`detail` is `This Idempotency-Key was already used with a different request` or "
        "`A request with this Idempotency-Key is still in progress`."
    ),
    429: _response(
        'Either the stored daily token quota failure, `{"detail": "The daily usage limit '
        'has been reached"}`, or the per-IP rate limit, `{"error": "Rate limit exceeded: '
        '5 per 1 minute"}`. The rate-limit response registers nothing and leaves the '
        "Idempotency-Key reusable; the quota failure is stored and replays for that key. No "
        "`Retry-After` header is sent.",
        AskRateLimitedResponse,
    ),
    500: _response(
        "`detail` is `Internal server error`: an unexpected error, or a stored "
        "`internal_error` / `lease_expired` failure replayed. The response does not say "
        "whether the question was persisted."
    ),
    502: _response("`detail` is `The answer service could not provide an answer`."),
    503: _response(
        "`detail` is `The answer service is busy; try again later` (stored failure) or "
        "`Chat is currently unavailable` (nothing registered)."
    ),
    504: _response("`detail` is `The answer service timed out`."),
}
