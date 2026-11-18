"""Pure HTTP mapping of the chat pipeline's outcomes (C10.3).

Nothing here touches FastAPI, a database session or a provider: it turns the stored error
codes (``app/rag/chat_error_codes.py``), the registration outcomes and the pipeline outcomes
into a status code and a FIXED public message. The C10.4 route decides how to render the
result (an ``HTTPException`` for errors, a structured body for the no-answer case).

What reaches the client is only ``HttpMapping.status_code`` and ``HttpMapping.detail``. The
stored error code, provider messages, exception text, configuration values and keys are never
part of a mapping, so they cannot leak through it. There is no ``Retry-After`` field on
purpose: a provider's retry-after is consumed by the pipeline's own single retry and is not
stored anywhere, so no accurate value exists to send.

Classes of failure (see ``ERROR_CODE_MAPPING``):

    client      404 conversation missing, 409 idempotency conflicts, 429 own daily quota
    upstream    502 / 503 / 504 the answer provider, never the caller's doing
    internal    500 fixed ``Internal server error``

Known limitations (C9 is not changed by C10.3, so both are accepted and documented):

* A question that passes the 2000-character validation but exceeds the embedder's 512 query
  tokens is rejected by the embedder inside the pipeline. The pipeline persists it as
  ``internal_error`` (``FailureKind.INVALID_INPUT`` is not stored), so it maps to HTTP 500.
* A persisted ``quota_exceeded`` failure is replayed for the same idempotency key without
  looking at the quota again, so it stays HTTP 429 even after the UTC quota day has rolled
  over. The client must use a NEW Idempotency-Key to retry.
"""

from __future__ import annotations

from dataclasses import dataclass
from types import MappingProxyType
from typing import Final

from app.rag import chat_error_codes as codes
from app.rag.chat_pipeline import PipelineOutcome
from app.rag.chat_request_registration import RegistrationOutcome

__all__ = [
    "CHAT_UNAVAILABLE",
    "ERROR_CODE_MAPPING",
    "INTERNAL_ERROR",
    "IN_PROGRESS",
    "KEY_REUSED",
    "NOT_FOUND",
    "HttpMapping",
    "map_error_code",
    "map_pipeline_outcome",
    "map_registration_outcome",
]


@dataclass(frozen=True, slots=True)
class HttpMapping:
    """How one outcome is shown to the client.

    ``no_answer`` marks the one success that is not an answer (``no_context``): status 200 and
    no stored message. The dataclass has no id, header or code field, so nothing but the status
    and the fixed text can be taken from it.
    """

    status_code: int
    detail: str
    no_answer: bool = False

    def __post_init__(self) -> None:
        if type(self.detail) is not str or self.detail == "":
            raise ValueError("detail must be a non-empty string")
        if self.no_answer:
            if self.status_code != 200:
                raise ValueError("a no-answer outcome is HTTP 200")
        elif not 400 <= self.status_code <= 599:
            raise ValueError("an error mapping is an HTTP 4xx or 5xx")


NOT_FOUND: Final = HttpMapping(404, "Not found")
INTERNAL_ERROR: Final = HttpMapping(500, "Internal server error")
CHAT_UNAVAILABLE: Final = HttpMapping(503, "Chat is currently unavailable")
KEY_REUSED: Final = HttpMapping(
    409, "This Idempotency-Key was already used with a different request"
)
IN_PROGRESS: Final = HttpMapping(
    409, "A request with this Idempotency-Key is still in progress"
)

_BUSY: Final = HttpMapping(503, "The answer service is busy; try again later")
_TIMEOUT: Final = HttpMapping(504, "The answer service timed out")
_BAD_GATEWAY: Final = HttpMapping(502, "The answer service could not provide an answer")
_QUOTA: Final = HttpMapping(429, "The daily usage limit has been reached")
_NO_ANSWER: Final = HttpMapping(
    200, "No relevant information was found in your documents", no_answer=True
)

# One explicit entry per member of ALL_ERROR_CODES (tests/test_chat_errors.py fails if a code
# is added to the vocabulary without an entry here).
ERROR_CODE_MAPPING: Final = MappingProxyType(
    {
        codes.CONVERSATION_NOT_FOUND: NOT_FOUND,
        codes.NO_CONTEXT: _NO_ANSWER,
        codes.QUOTA_EXCEEDED: _QUOTA,
        codes.PROVIDER_RATE_LIMITED: _BUSY,
        codes.PROVIDER_TIMEOUT: _TIMEOUT,
        codes.PROVIDER_UNAVAILABLE: _BAD_GATEWAY,
        codes.PROVIDER_REJECTED: _BAD_GATEWAY,
        codes.INVALID_RESPONSE: _BAD_GATEWAY,
        codes.LEASE_EXPIRED: INTERNAL_ERROR,
        codes.INTERNAL_ERROR: INTERNAL_ERROR,
    }
)

_REGISTRATION_OUTCOME_MAPPING: Final = MappingProxyType(
    {
        # The request is (or already was) registered: the pipeline decides, replays included.
        RegistrationOutcome.CREATED: None,
        RegistrationOutcome.SUCCEEDED_REPLAY: None,
        RegistrationOutcome.FAILED_REPLAY: None,
        RegistrationOutcome.IN_PROGRESS_REPLAY: IN_PROGRESS,
        RegistrationOutcome.KEY_REUSED_DIFFERENT_REQUEST: KEY_REUSED,
    }
)

_PIPELINE_OUTCOME_MAPPING: Final = MappingProxyType(
    {
        PipelineOutcome.ANSWERED: None,
        PipelineOutcome.REPLAYED_SUCCESS: None,
        PipelineOutcome.IN_PROGRESS_ELSEWHERE: IN_PROGRESS,
        PipelineOutcome.STOPPED: INTERNAL_ERROR,
        PipelineOutcome.NOT_FOUND: INTERNAL_ERROR,
        PipelineOutcome.INCONSISTENT: INTERNAL_ERROR,
    }
)
# These two carry a stored error code, which ERROR_CODE_MAPPING translates.
_PIPELINE_OUTCOMES_WITH_CODE: Final = frozenset(
    {PipelineOutcome.FAILED, PipelineOutcome.REPLAYED_FAILURE}
)


def map_error_code(code: object) -> HttpMapping:
    """The mapping of a stored error code; anything unknown fails closed as a plain 500."""
    if type(code) is str:
        mapping = ERROR_CODE_MAPPING.get(code)
        if mapping is not None:
            return mapping
    return INTERNAL_ERROR


def map_registration_outcome(outcome: RegistrationOutcome) -> HttpMapping | None:
    """None when the request may go on to the pipeline, else the HTTP error to return."""
    if outcome not in _REGISTRATION_OUTCOME_MAPPING:
        return INTERNAL_ERROR
    return _REGISTRATION_OUTCOME_MAPPING[outcome]


def map_pipeline_outcome(
    outcome: PipelineOutcome, error_code: object = None
) -> HttpMapping | None:
    """None for a published or replayed answer; otherwise the status and fixed text.

    ``no_context`` is a 200 mapping with ``no_answer`` set (not None): the request finished,
    but there is no answer and no stored message to point at.
    """
    if outcome in _PIPELINE_OUTCOMES_WITH_CODE:
        return map_error_code(error_code)
    if outcome not in _PIPELINE_OUTCOME_MAPPING:
        return INTERNAL_ERROR
    return _PIPELINE_OUTCOME_MAPPING[outcome]
