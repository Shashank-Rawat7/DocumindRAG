"""Call recording and the hard one-call cap for the C9.7 live smoke test.

Two layers, both private to the smoke test:

* ``CapturingTransport`` is an ``httpx`` transport wrapped around the real one. It lets exactly
  ``max_requests`` HTTP requests through (a second one raises ``httpx.ReadError`` BEFORE anything
  is sent; deliberately not a ``ConnectError``, so the Groq adapter classifies it as UNCERTAIN and
  never as a never-sent, zero-charge rejection). For the one
  request it records the parameters that were sent, the status, the latency and a whitelist of
  response fields. It never reads ``message`` or any reasoning field of the response: only the
  number of choices, ``finish_reason``, ``model`` and the numeric ``usage`` counts are looked at.
* ``RecordingProvider`` wraps any ``ChatProvider``. It lets exactly ``max_calls`` calls reach the
  inner provider; any further call returns an UNCERTAIN ``provider_unavailable`` result (never a
  zero-charge rejection) without calling anything. It records the provider-level result and
  wall-clock latency.

Nothing here retries, sleeps, touches the database or logs. Only class names are ever recorded for
exceptions.
"""

from __future__ import annotations

import json
import time
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any, Final

import httpx

from app.rag import chat_error_codes as codes
from app.rag.chat_provider import (
    ChatProvider,
    ProviderResult,
    ProviderResultKind,
    uncertain,
)

__all__ = [
    "SENT_PARAMETER_NAMES",
    "CapturingTransport",
    "ForbiddenProvider",
    "HttpCapture",
    "ProviderCallForbiddenError",
    "RecordingProvider",
]

# The request parameters that are copied into the evidence. Message CONTENT is never copied.
SENT_PARAMETER_NAMES: Final = (
    "model",
    "temperature",
    "max_completion_tokens",
    "reasoning_effort",
    "stream",
)
_RESPONSE_HEADERS: Final = (
    "retry-after",
    "x-request-id",
    "x-ratelimit-remaining-requests",
    "x-ratelimit-remaining-tokens",
)


@dataclass(slots=True)
class HttpCapture:
    """What the transport saw for the single permitted request."""

    sent: bool = False
    sent_parameters: dict[str, Any] = field(default_factory=dict)
    message_roles: list[str] = field(default_factory=list)
    status_code: int | None = None
    latency_ms: float | None = None
    transport_error_class: str | None = None
    choices_count: int | None = None
    finish_reason: str | None = None
    response_model: str | None = None
    prompt_tokens: int | None = None
    completion_tokens: int | None = None
    total_tokens: int | None = None
    reasoning_tokens: int | None = None
    response_headers: dict[str, str] = field(default_factory=dict)

    def as_dict(self) -> dict[str, Any]:
        return {
            "sent": self.sent,
            "sent_parameters": dict(self.sent_parameters),
            "message_roles": list(self.message_roles),
            "status_code": self.status_code,
            "latency_ms": self.latency_ms,
            "transport_error_class": self.transport_error_class,
            "choices_count": self.choices_count,
            "finish_reason": self.finish_reason,
            "response_model": self.response_model,
            "prompt_tokens": self.prompt_tokens,
            "completion_tokens": self.completion_tokens,
            "total_tokens": self.total_tokens,
            "reasoning_tokens": self.reasoning_tokens,
            "response_headers": dict(self.response_headers),
        }


def _plain_int(value: object) -> int | None:
    return value if type(value) is int and value >= 0 else None


class CapturingTransport(httpx.BaseTransport):
    """Wraps ``inner``; allows ``max_requests`` requests; records the whitelisted facts."""

    def __init__(
        self,
        inner: httpx.BaseTransport,
        *,
        max_requests: int = 1,
        clock: Callable[[], float] = time.perf_counter,
    ) -> None:
        if type(max_requests) is not int or max_requests < 1:
            raise ValueError("max_requests must be an int >= 1")
        self._inner = inner
        self._max = max_requests
        self._clock = clock
        self.requests_seen = 0
        self.requests_blocked = 0
        self.capture = HttpCapture()

    def close(self) -> None:
        self._inner.close()

    def handle_request(self, request: httpx.Request) -> httpx.Response:
        self.requests_seen += 1
        if self.requests_seen > self._max:
            self.requests_blocked += 1
            # Raised before anything is sent. Deliberately NOT a ConnectError/ConnectTimeout/
            # PoolTimeout: the adapter treats those as "never sent" (a zero-charge rejection), and a
            # blocked retry must never turn an ambiguous first request into one. A ReadError is
            # classified UNCERTAIN, so the attempt stays billable.
            raise httpx.ReadError("request cap reached", request=request)
        self._record_request(request)
        started = self._clock()
        try:
            response = self._inner.handle_request(request)
            response.read()  # buffer the body so it can be inspected and then read again
        except Exception as exc:
            self.capture.latency_ms = round((self._clock() - started) * 1000, 3)
            self.capture.transport_error_class = type(exc).__name__
            raise
        self.capture.latency_ms = round((self._clock() - started) * 1000, 3)
        self._record_response(response)
        return response

    # ----- whitelisted extraction -----

    def _record_request(self, request: httpx.Request) -> None:
        self.capture.sent = True
        try:
            body = json.loads(request.content)
        except (ValueError, TypeError):
            return
        if not isinstance(body, dict):
            return
        self.capture.sent_parameters = {
            name: body[name] for name in SENT_PARAMETER_NAMES if name in body
        }
        messages = body.get("messages")
        if isinstance(messages, list):
            self.capture.message_roles = [
                m.get("role")
                for m in messages
                if isinstance(m, dict) and type(m.get("role")) is str
            ]

    def _record_response(self, response: httpx.Response) -> None:
        capture = self.capture
        capture.status_code = response.status_code
        for name in _RESPONSE_HEADERS:
            value = response.headers.get(name)
            if value is not None and len(value) <= 128:
                capture.response_headers[name] = value
        try:
            body = json.loads(response.content)
        except (ValueError, TypeError):
            return
        if not isinstance(body, dict):
            return
        choices = body.get("choices")
        if isinstance(choices, list):
            capture.choices_count = len(choices)
            if len(choices) == 1 and isinstance(choices[0], dict):
                reason = choices[0].get(
                    "finish_reason"
                )  # message / reasoning is never touched
                capture.finish_reason = reason if type(reason) is str else None
        model = body.get("model")
        capture.response_model = (
            model if type(model) is str and len(model) <= 200 else None
        )
        usage = body.get("usage")
        if isinstance(usage, dict):
            capture.prompt_tokens = _plain_int(usage.get("prompt_tokens"))
            capture.completion_tokens = _plain_int(usage.get("completion_tokens"))
            capture.total_tokens = _plain_int(usage.get("total_tokens"))
            details = usage.get("completion_tokens_details")
            if isinstance(details, dict):  # a COUNT, not reasoning content
                capture.reasoning_tokens = _plain_int(details.get("reasoning_tokens"))


class RecordingProvider:
    """Counts calls, enforces ``max_calls`` and records the provider-level result."""

    def __init__(
        self,
        inner: ChatProvider,
        *,
        max_calls: int = 1,
        clock: Callable[[], float] = time.perf_counter,
    ) -> None:
        if type(max_calls) is not int or max_calls < 0:
            raise ValueError("max_calls must be an int >= 0")
        self._inner = inner
        self._max = max_calls
        self._clock = clock
        self.calls_made = 0  # calls that reached the inner provider
        self.calls_blocked = 0
        self.latency_ms: float | None = None
        self.result: ProviderResult | None = None
        self.raised_class: str | None = None

    def generate(self, system_message: str, user_message: str) -> ProviderResult:
        if self.calls_made >= self._max:
            self.calls_blocked += 1
            return uncertain(
                codes.PROVIDER_UNAVAILABLE
            )  # never a zero-charge rejection
        self.calls_made += 1
        started = self._clock()
        try:
            result = self._inner.generate(system_message, user_message)
        except BaseException as exc:
            self.latency_ms = round((self._clock() - started) * 1000, 3)
            self.raised_class = type(exc).__name__
            raise
        self.latency_ms = round((self._clock() - started) * 1000, 3)
        self.result = result
        return result

    def result_summary(self) -> dict[str, Any] | None:
        """Kind, code and usage of the one result; the answer text is not part of it."""
        result = self.result
        if result is None:
            return None
        usage = result.usage
        return {
            "kind": result.kind.value,
            "error_code": result.error_code,
            "retry_after_ms": result.retry_after_ms,
            "prompt_tokens": None if usage is None else usage.prompt_tokens,
            "completion_tokens": None if usage is None else usage.completion_tokens,
            "total_tokens": None if usage is None else usage.total_tokens,
            "answer_chars": len(result.content)
            if result.kind is ProviderResultKind.COMPLETED
            else None,
        }


class ForbiddenProvider:
    """A provider that must never be called (S2, S3, S4). Calling it is recorded and raises."""

    def __init__(self) -> None:
        self.calls = 0

    def generate(self, system_message: str, user_message: str) -> ProviderResult:
        self.calls += 1
        raise ProviderCallForbiddenError("this scenario must make zero provider calls")


class ProviderCallForbiddenError(Exception):
    """Raised when a zero-call scenario reaches the provider."""
