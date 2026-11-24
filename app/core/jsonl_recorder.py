"""O1.1: local, metadata-only JSONL recorder.

A small, self-contained component. The application obtains a recorder through
``app.core.observability_config.get_recorder`` (O1.2), and ``POST /api/v1/ask`` records one event
per call that enters the endpoint body (O1.3). It appends one JSON object per line to a local
file, and it only ever accepts events that match a fixed schema of identifiers, enumerated names,
flags and numbers.

Event schema (``schema_version`` 1)
-----------------------------------
Callers pass an ``event`` mapping; the recorder adds two reserved fields to every record:

    schema_version  the integer ``SCHEMA_VERSION`` (callers may not supply it)
    recorded_at     UTC ISO-8601 with milliseconds and a ``Z`` suffix (callers may not supply it)

The only event type in version 1 is ``chat_ask`` (one per ``/ask`` call that enters the endpoint
body). Its fields are all required; the nullable ones must be given explicitly as ``None``:

    event            "chat_ask"
    http_request_id  canonical lower-case UUID string (the middleware's X-Request-ID)
    chat_request_id  integer 1..2**31-1, or None (no chat request row exists yet)
    owner_id         integer 1..2**31-1
    conversation_id  integer 1..2**31-1, or None
    outcome          one of ``OUTCOMES``
    error_code       one of ``ERROR_CODES``, or None
    failure_kind     one of ``FAILURE_KINDS``, or None
    replayed         bool
    http_status      integer 100..599
    duration_ms      integer or float, 0..86,400,000 (finite)

Free text cannot get in: strings are accepted only as a UUID or as a member of a fixed set, every
other field is a bounded number or a bool, and anything else (unknown fields, extra keys,
arbitrary objects, ``bool`` where an integer is expected, string subclasses, NaN, ...) is rejected.
Validation errors carry a fixed reason code and, at most, the name of a schema field. They never
contain a value, and an unknown key is never echoed back.

Failure handling
----------------
``JsonlRecorder.record`` never raises for anything an application can cause: a bad event, a
failing clock, a missing directory, a full disk or a permission error all return ``False``. Each
failure writes one WARNING to the ``documind`` logger that names only the exception class
(``jsonl recorder failed: OSError``): no message, no path, no event. Consequences worth knowing:
a persistent failure logs once per event, and a write that fails half-way can leave a partial
last line, so readers must skip lines that do not parse. ``KeyboardInterrupt`` and ``SystemExit``
are not swallowed. The constructor does not touch the file system and does not create
directories; configuration mistakes (a wrong path type, an empty path) raise at construction,
with messages that do not include the value.

Concurrency
-----------
Writes from different threads of ONE process are serialized by a single module-level lock that
every ``JsonlRecorder`` instance shares, so two instances on the same file cannot interleave
either. The lock does NOT provide multi-process synchronization. Several worker processes
appending to one file rely only on the operating system's append semantics, which are not
guaranteed to keep lines intact on every platform or file system. Give each process its own
file (or run one worker) when whole lines matter.

This module imports only the standard library, so importing it needs no environment, no
database and no application settings.
"""

from __future__ import annotations

import contextlib
import json
import logging
import os
import threading
import uuid
from collections.abc import Callable, Mapping
from datetime import datetime, timezone
from typing import ClassVar, Final, Protocol

__all__ = [
    "ERROR_CODES",
    "EVENT_CHAT_ASK",
    "FAILURE_KINDS",
    "OUTCOMES",
    "SCHEMA_VERSION",
    "EventValidationError",
    "JsonlRecorder",
    "NullRecorder",
    "Recorder",
    "encode_event",
    "validate_event",
]

logger = logging.getLogger("documind")

SCHEMA_VERSION: Final = 1
EVENT_CHAT_ASK: Final = "chat_ask"

# Fixed vocabularies. They mirror the pipeline's own enumerations (a test pins them against the
# source) but are written out here so this module stays independent of the application.
OUTCOMES: Final = frozenset(
    {
        "answered",
        "replayed_success",
        "replayed_failure",
        "failed",
        "in_progress_elsewhere",
        "stopped",
        "not_found",
        "inconsistent",
        # An /ask refused before the pipeline ran (registration refused it): no chat request
        # row exists or the request was never started.
        "registration_refused",
        # An exception escaped the /ask endpoint body. No pipeline result exists, so the event
        # carries no error_code and no failure_kind.
        "unhandled_exception",
    }
)
ERROR_CODES: Final = frozenset(
    {
        "conversation_not_found",
        "no_context",
        "quota_exceeded",
        "provider_rate_limited",
        "provider_timeout",
        "provider_unavailable",
        "provider_rejected",
        "invalid_response",
        "lease_expired",
        "internal_error",
    }
)
FAILURE_KINDS: Final = frozenset({"invalid_input", "unexpected"})

_ID_MAX: Final = 2**31 - 1  # the database's integer columns are 32-bit
_DURATION_MAX_MS: Final = 86_400_000  # one day


class EventValidationError(ValueError):
    """An event does not match the schema.

    ``reason`` is one of a few fixed codes and ``field`` is a schema field name or None. The
    message is built from those two only, never from a value or an unknown key.
    """

    def __init__(self, reason: str, field: str | None = None) -> None:
        self.reason = reason
        self.field = field
        super().__init__(reason if field is None else f"{reason}: {field}")


_NOT_A_MAPPING: Final = "not_a_mapping"
_UNKNOWN_EVENT: Final = "unknown_event"
_UNKNOWN_FIELD: Final = "unknown_field"
_MISSING_FIELD: Final = "missing_field"
_INVALID_VALUE: Final = "invalid_value"
_INVALID_CLOCK: Final = "invalid_clock"

_Check = Callable[[object], bool]


def _one_of(allowed: frozenset[str]) -> _Check:
    def check(value: object) -> bool:
        return type(value) is str and value in allowed

    return check


def _is_id(value: object) -> bool:
    return type(value) is int and 1 <= value <= _ID_MAX


def _is_bool(value: object) -> bool:
    return type(value) is bool


def _is_http_status(value: object) -> bool:
    return type(value) is int and 100 <= value <= 599


def _is_duration(value: object) -> bool:
    # NaN and the infinities fail the range comparison, so no separate finiteness test is needed.
    if type(value) is int or type(value) is float:
        return 0 <= value <= _DURATION_MAX_MS
    return False


def _is_uuid(value: object) -> bool:
    if type(value) is not str or len(value) != 36:
        return False
    try:
        return str(uuid.UUID(value)) == value  # canonical form only: lower case, hyphenated
    except ValueError:
        return False


def _nullable(check: _Check) -> _Check:
    def nullable_check(value: object) -> bool:
        return value is None or check(value)

    return nullable_check


_SCHEMAS: Final[dict[str, dict[str, _Check]]] = {
    EVENT_CHAT_ASK: {
        "http_request_id": _is_uuid,
        "chat_request_id": _nullable(_is_id),
        "owner_id": _is_id,
        "conversation_id": _nullable(_is_id),
        "outcome": _one_of(OUTCOMES),
        "error_code": _nullable(_one_of(ERROR_CODES)),
        "failure_kind": _nullable(_one_of(FAILURE_KINDS)),
        "replayed": _is_bool,
        "http_status": _is_http_status,
        "duration_ms": _is_duration,
    },
}


def validate_event(event: object) -> dict[str, object]:
    """Return a clean copy of ``event`` or raise ``EventValidationError``.

    Every schema field must be present and valid; any other key is rejected.
    """
    if not isinstance(event, Mapping):
        raise EventValidationError(_NOT_A_MAPPING)
    kind = event.get("event")
    if type(kind) is not str or kind not in _SCHEMAS:
        raise EventValidationError(_UNKNOWN_EVENT)
    schema = _SCHEMAS[kind]
    for key in event:
        if type(key) is not str or (key != "event" and key not in schema):
            raise EventValidationError(_UNKNOWN_FIELD)  # the key itself is never echoed
    clean: dict[str, object] = {"event": kind}
    for name, check in schema.items():
        if name not in event:
            raise EventValidationError(_MISSING_FIELD, name)
        value = event[name]
        if not check(value):
            raise EventValidationError(_INVALID_VALUE, name)
        clean[name] = value
    return clean


def _format_timestamp(moment: datetime) -> str:
    return moment.astimezone(timezone.utc).isoformat(timespec="milliseconds").replace("+00:00", "Z")  # noqa: UP017 - Python 3.10


def encode_event(event: object, *, recorded_at: datetime) -> bytes:
    """Validate ``event`` and return its complete JSONL line (UTF-8, ending in a newline).

    ``recorded_at`` must be a timezone-aware datetime. The line is compact (no spaces after
    separators) with sorted keys, and it never contains a raw newline inside the JSON.
    """
    clean = validate_event(event)
    if not isinstance(recorded_at, datetime) or recorded_at.utcoffset() is None:
        raise EventValidationError(_INVALID_CLOCK)
    record = {
        "schema_version": SCHEMA_VERSION,
        "recorded_at": _format_timestamp(recorded_at),
        **clean,
    }
    line = json.dumps(
        record, ensure_ascii=False, allow_nan=False, separators=(",", ":"), sort_keys=True
    )
    return (line + "\n").encode()  # str.encode() defaults to UTF-8


class Recorder(Protocol):
    """What the application depends on: ``record`` returns True only if a line was written."""

    def record(self, event: Mapping[str, object]) -> bool: ...


class NullRecorder:
    """The disabled recorder: accepts anything, validates nothing, writes nothing."""

    def record(self, event: Mapping[str, object]) -> bool:
        return False


def _utc_now() -> datetime:
    return datetime.now(timezone.utc)  # noqa: UP017 - Python 3.10


def _private_opener(path: str, flags: int) -> int:
    return os.open(path, flags, 0o600)  # owner-only on POSIX; Windows ignores the mode bits


def _report_failure(exc: Exception) -> None:
    """One WARNING naming the exception class only; logging trouble is swallowed too."""
    with contextlib.suppress(Exception):
        logger.warning("jsonl recorder failed: %s", type(exc).__name__)


class JsonlRecorder:
    """Append validated events to one local file, one line each. See the module docstring.

    The file is opened for appending (and created, owner-only on POSIX) for every record, so a
    deleted or rotated file is simply recreated. Parent directories are never created.
    """

    # One lock for every instance in the process: two recorders on the same file stay serialized.
    # This is thread safety only, not multi-process synchronization (see the module docstring).
    _write_lock: ClassVar[threading.Lock] = threading.Lock()

    def __init__(
        self,
        path: str | os.PathLike[str],
        *,
        clock: Callable[[], datetime] | None = None,
    ) -> None:
        if not isinstance(path, (str, os.PathLike)):
            raise TypeError("path must be a str or os.PathLike")
        text = os.fspath(path)
        if not isinstance(text, str) or not text or "\x00" in text:
            raise ValueError("path must be a non-empty string without NUL characters")
        self._path = text
        self._clock = _utc_now if clock is None else clock

    def _append(self, data: bytes) -> None:
        with open(self._path, "ab", opener=_private_opener) as handle:
            handle.write(data)

    def record(self, event: Mapping[str, object]) -> bool:
        """Write ``event`` as one line. True if written; False on any failure (never raises)."""
        try:
            data = encode_event(event, recorded_at=self._clock())
            with self._write_lock:
                self._append(data)
        except Exception as exc:  # noqa: BLE001 - the recorder must never affect the caller
            _report_failure(exc)
            return False
        return True
