"""Route-time chat readiness (C9.6).

``get_ready_chat_settings`` is what a chat route (C10) calls before it does any chat work. It
refuses live chat unless

1. LangSmith tracing is off (fail closed, evaluated on EVERY call, never cached), and
2. the chat settings are valid (``load_chat_settings``, which reads the application's central
   ``Settings``: process environment and ``.env``; the validated settings are cached).

Application startup does not depend on any of this: nothing here runs at import, and the app
starts without Groq credentials (document upload and indexing keep working). Only live chat is
refused.

LangSmith. Live questions, retrieved passages and answers must not leave the process, so a
process in which LangSmith tracing is enabled does not run chat. Nothing is silently disabled.
Two things are checked, and either one refuses:

* the installed library's own ``langsmith.utils.tracing_is_enabled()`` (the check langchain-core
  uses, langchain_core/tracers/context.py ``_tracing_v2_is_enabled``). In langsmith 0.15.0 it
  honours a tracing context or global override first, then reads ``*_TRACING_V2`` before
  ``*_TRACING`` and compares the value with the exact string ``"true"``;
* the environment variables themselves, with the library's own broader ``is_truish`` (it also
  accepts ``TRUE`` and ``1``). That catches what ``tracing_is_enabled`` can miss: it caches
  environment reads, and a ``LANGCHAIN_TRACING_V2=false`` masks ``LANGSMITH_TRACING=true`` there.
  Refusing in the masked case is deliberate: the precedence is a library detail.

The variables are the four names the library reads: ``LANGSMITH_TRACING``,
``LANGSMITH_TRACING_V2``, ``LANGCHAIN_TRACING`` and ``LANGCHAIN_TRACING_V2``. Messages name
variables, never values; nothing is logged.

The settings cache holds only a successful result. A failure is never cached, so fixing the
environment (or ``.env``) takes effect on the next call. ``reset_chat_settings_cache`` clears
the cache (tests, or a process that deliberately reloads its environment).

Import is free of side effects: ``langsmith`` is imported lazily inside the check.

Absent versus broken. Only a GENUINELY ABSENT LangSmith (``importlib.util.find_spec`` finds no
``langsmith`` package, which does not import it) falls back to the truthiness rule written out
here: with nothing installed there is nothing that could trace. An installed LangSmith that
cannot be used fails closed: its tracing helpers failing to import (broken or incompatible
install), ``is_truish`` raising, or ``tracing_is_enabled`` raising all refuse live chat with a
``ChatTracingEnabledError``. The exception raised by the library is never included in a message.
"""

from __future__ import annotations

import importlib.util
import os
import threading
from collections.abc import Mapping

from app.core.chat_config import ChatConfigError, ChatSettings, load_chat_settings

__all__ = [
    "TRACING_ENV_VARS",
    "ChatTracingEnabledError",
    "assert_tracing_disabled",
    "get_ready_chat_settings",
    "reset_chat_settings_cache",
    "tracing_enabled_variables",
]

TRACING_ENV_VARS = (
    "LANGSMITH_TRACING",
    "LANGSMITH_TRACING_V2",
    "LANGCHAIN_TRACING",
    "LANGCHAIN_TRACING_V2",
)

_PROCESS_STATE = "a LangSmith tracing context or global setting"
_UNUSABLE = (
    "live chat is refused because LangSmith is installed but its tracing check cannot be "
    "used (broken or incompatible installation); repair or remove the package"
)


class ChatTracingEnabledError(ChatConfigError):
    """LangSmith tracing is enabled, so live chat is refused. Names variables, never values."""


def _langsmith_installed() -> bool:
    """False only when no ``langsmith`` package exists. Does not import it."""
    try:
        return importlib.util.find_spec("langsmith") is not None
    except Exception:  # noqa: BLE001 - cannot tell, so treat it as installed (fail closed)
        return True


def _truish(value: str) -> bool:
    if not _langsmith_installed():
        return value.lower() == "true" or value == "1"
    try:
        from langsmith.utils import is_truish

        return bool(is_truish(value))
    except Exception:  # noqa: BLE001 - installed but unusable: refuse, never guess
        raise ChatTracingEnabledError(_UNUSABLE) from None


def tracing_enabled_variables(
    environ: Mapping[str, str] | None = None,
) -> tuple[str, ...]:
    """Names of the tracing variables whose value enables tracing (never the values).

    Raises ChatTracingEnabledError when LangSmith is installed but unusable.
    """
    source = os.environ if environ is None else environ
    enabled = []
    for name in TRACING_ENV_VARS:
        value = source.get(name)
        if type(value) is str and value.strip() != "" and _truish(value):
            enabled.append(name)
    return tuple(enabled)


def _library_says_enabled() -> bool:
    if not _langsmith_installed():
        return False  # genuinely absent: the environment check is all there is
    try:
        from langsmith.utils import tracing_is_enabled

        return bool(tracing_is_enabled())
    except Exception:  # noqa: BLE001 - installed but unusable: refuse, never guess
        raise ChatTracingEnabledError(_UNUSABLE) from None


def assert_tracing_disabled(environ: Mapping[str, str] | None = None) -> None:
    """Raise ChatTracingEnabledError if LangSmith tracing is, or may be, enabled.

    With ``environ`` given, only that mapping is inspected (the library's process-wide state is
    not consulted), which is how tests drive the environment half.
    """
    names = tracing_enabled_variables(environ)
    if names:
        raise ChatTracingEnabledError(
            "live chat is refused because LangSmith tracing is enabled by "
            + ", ".join(names)
            + "; unset it (live questions and answers must not be sent to LangSmith)"
        )
    if environ is None and _library_says_enabled():
        raise ChatTracingEnabledError(
            "live chat is refused because LangSmith tracing is enabled in this process by "
            + _PROCESS_STATE
            + " or by an environment value the library accepts"
        )


_LOCK = threading.Lock()
_SETTINGS: ChatSettings | None = None


def get_ready_chat_settings() -> ChatSettings:
    """Validated chat settings, or raise ChatConfigError (ChatTracingEnabledError for tracing)."""
    global _SETTINGS
    assert_tracing_disabled()  # every call: tracing can be switched on after the first success
    settings = _SETTINGS
    if settings is None:
        with _LOCK:
            if _SETTINGS is None:
                _SETTINGS = load_chat_settings()
            settings = _SETTINGS
    return settings


def reset_chat_settings_cache() -> None:
    """Forget the cached settings; the next ``get_ready_chat_settings`` validates again."""
    global _SETTINGS
    with _LOCK:
        _SETTINGS = None
