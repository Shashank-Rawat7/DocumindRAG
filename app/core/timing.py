"""Metadata-only stage timing (cold-start latency checkpoint 1).

One log line per timed stage, on the ``documind.timing`` logger (a child of the application's
``documind`` logger, so it uses the same handlers and can be filtered on its own):

    timing stage=<name> duration_ms=<number> status=<ok|error> [chat_request_id=<id>]
        [error_type=<exception class name>] [<count_name>=<int> ...]

Privacy: nothing else can be written. Counts are accepted only when they are real ints (a str,
float, bool or object is dropped), and an exception contributes its class name only, never its
message or traceback.

Behaviour: timing never changes the timed code. An exception propagates as the same object, and
a failure while writing the log line is ignored.

``status=ok`` means the block finished without raising. It does not say that the operation
succeeded in a business sense (a provider call can return a failure result without raising).

Thread safety: each ``timed`` object belongs to one ``with`` block; the request id is held in a
context variable; ``logging`` serialises its own handlers.
"""
from __future__ import annotations

import logging
from collections.abc import Iterator
from contextlib import contextmanager
from contextvars import ContextVar
from time import perf_counter

__all__ = ["chat_request_context", "log_timing", "timed"]

logger = logging.getLogger("documind.timing")

_CHAT_REQUEST_ID: ContextVar[int | None] = ContextVar(
    "documind_timing_chat_request_id", default=None
)


@contextmanager
def chat_request_context(chat_request_id: int) -> Iterator[None]:
    """Attach ``chat_request_id`` to every timing line written inside the block."""
    token = _CHAT_REQUEST_ID.set(chat_request_id)
    try:
        yield
    finally:
        _CHAT_REQUEST_ID.reset(token)


def log_timing(
    stage: str,
    duration_ms: float,
    *,
    error_type: str | None = None,
    **counts: object,
) -> None:
    """Write one timing line. ``stage`` and the count names are constants in the caller."""
    try:
        parts = [
            f"timing stage={stage}",
            f"duration_ms={duration_ms:.3f}",
            f"status={'ok' if error_type is None else 'error'}",
        ]
        request_id = _CHAT_REQUEST_ID.get()
        if type(request_id) is int:
            parts.append(f"chat_request_id={request_id}")
        if error_type is not None:
            parts.append(f"error_type={error_type}")
        parts.extend(
            f"{name}={value}" for name, value in counts.items() if type(value) is int
        )
        logger.info(" ".join(parts))
    except Exception:  # noqa: BLE001 - timing must never change the timed code
        pass


class timed:  # noqa: N801 - used as a context manager, like contextlib.suppress
    """Time a ``with`` block and log it, whether it returns or raises.

    The ``as`` value is a dict: counts put into it are added to the line. With
    ``enabled=False`` ``perf_counter()`` is still read on entry, but no duration is calculated
    or logged on exit.
    """

    __slots__ = ("_counts", "_enabled", "_stage", "_started")

    def __init__(self, stage: str, *, enabled: bool = True) -> None:
        self._stage = stage
        self._enabled = enabled
        self._counts: dict[str, object] = {}
        self._started = 0.0

    def __enter__(self) -> dict[str, object]:
        self._started = perf_counter()
        return self._counts

    def __exit__(self, exc_type, exc, traceback) -> bool:
        if self._enabled:
            log_timing(
                self._stage,
                (perf_counter() - self._started) * 1000,
                error_type=None if exc_type is None else exc_type.__name__,
                **self._counts,
            )
        return False  # never swallow
