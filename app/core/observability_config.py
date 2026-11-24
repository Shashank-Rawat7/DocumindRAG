"""O1.2: opt-in configuration for the JSONL recorder.

Design rules (they follow ``app/core/chat_config.py``):

* Recording is DISABLED by default. The only setting is ``OBSERVABILITY_JSONL_PATH``: unset or
  empty means disabled, a valid absolute path enables a ``JsonlRecorder`` writing to that file.
  There is no default path.
* The variable is read from the PROCESS ENVIRONMENT ONLY. It must NOT be put in the ``.env``
  file: the application's ``Settings`` rejects unknown keys, so an extra line there makes the
  application fail to start. This module never imports ``app.core.config``.
* ``load_observability_config`` is a pure function of the mapping it is given (the process
  environment by default). Nothing here reads the environment, builds a recorder or touches the
  file system when the module is imported.
* Validation is string-only. It never opens, stats, creates or resolves anything: no directory
  and no file is created while loading the configuration or building the recorder. The file
  appears on the first ``record()`` call, and its directory must already exist (the recorder
  never creates directories).
* Error messages name the variable and the rule, never the supplied value.

``get_recorder`` caches a successful result, as ``get_ready_chat_settings`` does: a change of the
environment is not seen until the cache is reset. A failure is never cached, and an invalid
setting never turns into a default path or into a silent ``NullRecorder``: it raises
``ObservabilityConfigError`` every time. The caller decides what to do with the error. ``/ask``
(``app/api/chat.py``) catches it where it asks for the recorder and uses a ``NullRecorder`` for
that call, so that a mistyped optional setting cannot break ``/ask``.

The cache is reset through the private ``_reset_recorder_cache``, which is meant for tests only
and is deliberately not part of ``__all__``.
"""

from __future__ import annotations

import os
import re
import threading
from collections.abc import Mapping
from dataclasses import dataclass

from app.core.jsonl_recorder import JsonlRecorder, NullRecorder, Recorder

__all__ = [
    "ENV_JSONL_PATH",
    "ObservabilityConfig",
    "ObservabilityConfigError",
    "get_recorder",
    "load_observability_config",
]

ENV_JSONL_PATH = "OBSERVABILITY_JSONL_PATH"

MAX_PATH_CHARS = 4096

_FORBIDDEN_CHARS = re.compile(r'[\x00-\x1f\x7f"]')  # control characters and double quotes


class ObservabilityConfigError(Exception):
    """The observability configuration is invalid. Messages name the variable, never its value."""


@dataclass(frozen=True, slots=True)
class ObservabilityConfig:
    """Validated observability settings. ``jsonl_path`` is None when recording is disabled."""

    jsonl_path: str | None = None

    @property
    def enabled(self) -> bool:
        return self.jsonl_path is not None


def _invalid(rule: str) -> ObservabilityConfigError:
    return ObservabilityConfigError(f"invalid observability configuration: {ENV_JSONL_PATH} {rule}")


def load_observability_config(
    environ: Mapping[str, str] | None = None,
) -> ObservabilityConfig:
    """Validate the settings; raise ``ObservabilityConfigError`` for a malformed value.

    Reads only ``OBSERVABILITY_JSONL_PATH``. Unset or empty returns the disabled configuration.
    """
    source = os.environ if environ is None else environ
    if ENV_JSONL_PATH not in source:
        return ObservabilityConfig()
    raw = source[ENV_JSONL_PATH]
    if type(raw) is not str:
        raise _invalid("must be a string")
    if raw == "":
        return ObservabilityConfig()
    if raw != raw.strip():
        raise _invalid("must not have leading or trailing whitespace (check for a pasted newline)")
    if _FORBIDDEN_CHARS.search(raw) is not None:
        raise _invalid("must not contain control characters or double quotes")
    if len(raw) > MAX_PATH_CHARS:
        raise _invalid(f"must be at most {MAX_PATH_CHARS} characters")
    if not os.path.isabs(raw):
        raise _invalid("must be an absolute path (no default location is assumed)")
    if raw.endswith(("/", "\\")):
        raise _invalid("must name a file, not a directory (no trailing path separator)")
    return ObservabilityConfig(jsonl_path=raw)


_LOCK = threading.Lock()
_RECORDER: Recorder | None = None


def _build_recorder() -> Recorder:
    config = load_observability_config()
    if config.jsonl_path is None:
        return NullRecorder()
    return JsonlRecorder(config.jsonl_path)  # does not open or create the file


def get_recorder() -> Recorder:
    """The process-wide recorder: ``NullRecorder`` when disabled, else a ``JsonlRecorder``.

    The first successful call builds and caches it; later calls return that same object, even if
    the environment has changed since. An invalid setting raises ``ObservabilityConfigError`` on
    every call: a failure is never cached.
    """
    global _RECORDER
    recorder = _RECORDER
    if recorder is None:
        with _LOCK:
            if _RECORDER is None:
                _RECORDER = _build_recorder()
            recorder = _RECORDER
    return recorder


def _reset_recorder_cache() -> None:
    """Forget the cached recorder (tests only); the next ``get_recorder`` builds a new one."""
    global _RECORDER
    with _LOCK:
        _RECORDER = None
