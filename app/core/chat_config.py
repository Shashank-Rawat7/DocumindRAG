"""Chat (C9) configuration: validated settings and fixed limits.

Design rules (C9.1):

* Nothing here reads the environment, or imports ``app.core.config``, at import time. Importing
  this module never requires chat variables.
* ``CHAT_DAILY_TOKEN_LIMIT`` and ``GROQ_API_KEY`` are required and have no default. A
  missing or invalid value raises ``ChatConfigError``; chat must not run without them.
* Where the values come from (Option B, central configuration). With no argument,
  ``load_chat_settings`` asks the application's ``Settings`` class (app/core/config.py) for
  ``groq_api_key``, ``chat_daily_token_limit``, ``chat_model``,
  ``chat_contextualization_enabled``, ``chat_answer_tags_enabled``,
  ``chat_general_answers_enabled``, ``chat_history_enabled`` and
  ``chat_hybrid_answers_enabled``, so these variables are
  configured the same way as every other setting: the process environment, or the ``.env``
  file, the environment winning. ``Settings`` is built lazily, when this function runs (the
  import of ``app.core.config`` is inside the function), never at import of this module. The
  chat fields are optional there, so the application starts without them and only live chat
  is refused. All strict validation lives here, not in ``Settings``.
* With a mapping argument, only that mapping is used (neither the environment nor ``.env``
  is read). That is the pure form the tests use.

Limits that are not environment-driven are module constants.

MVP limitation (explicit): ``PER_REQUEST_TOKEN_CEILING`` bounds a *single* request only. It
is a sanity check, not a safeguard for Groq's tokens-per-minute (TPM) limit, which is shared
across all requests. Concurrent requests can exceed TPM even when each one respects the
ceiling. The first version accepts that and relies on 429 handling (one bounded retry, see
``RETRY_AFTER_MAX_SECONDS``).
"""

from __future__ import annotations

import re
from collections.abc import Mapping
from dataclasses import dataclass
from typing import Final

from pydantic import SecretStr

ENV_DAILY_TOKEN_LIMIT = "CHAT_DAILY_TOKEN_LIMIT"
ENV_GROQ_API_KEY = "GROQ_API_KEY"
ENV_MODEL = "CHAT_MODEL"
ENV_CONTEXTUALIZATION_ENABLED = "CHAT_CONTEXTUALIZATION_ENABLED"
ENV_ANSWER_TAGS_ENABLED = "CHAT_ANSWER_TAGS_ENABLED"
ENV_GENERAL_ANSWERS_ENABLED = "CHAT_GENERAL_ANSWERS_ENABLED"
ENV_HISTORY_ENABLED = "CHAT_HISTORY_ENABLED"
ENV_HYBRID_ANSWERS_ENABLED = "CHAT_HYBRID_ANSWERS_ENABLED"

# Activation lock (R5.3.4, D7): follow-up question contextualization stays off until it has
# been evaluated and explicitly approved. While this is False the environment variable cannot
# turn it on. Changing it is a reviewed code change, never configuration.
CONTEXTUALIZATION_ACTIVATION_APPROVED: Final = False

# Activation lock (CP5): tagged answers stay off until the experiment has passed, the C11 and
# smoke tooling can handle them and activation is separately approved. While this is False,
# CHAT_ANSWER_TAGS_ENABLED=true is a configuration error: chat is refused, never silently run
# without tags. Changing it is a reviewed code change, never configuration.
ANSWER_TAGS_ACTIVATION_APPROVED: Final = False

# Activation lock (CP3.1): general-knowledge answers, used only when there is no searchable
# chunk and the owner has no document. Approved for activation (CP1). They are still off unless
# CHAT_GENERAL_ANSWERS_ENABLED=true. Changing this is a reviewed code change, never
# configuration.
GENERAL_ANSWERS_ACTIVATION_APPROVED: Final = True

# Activation lock (CP4): earlier turns of the conversation in the answer prompt. Approved for
# activation (CP1); answer quality with history has not been evaluated with a real model. It is
# still off unless CHAT_HISTORY_ENABLED=true. Changing this is a reviewed code change, never
# configuration.
HISTORY_ACTIVATION_APPROVED: Final = True

# Activation lock (CP6): answers that add general knowledge to retrieved sources. Approved for
# activation (CP2) although the CP6.3 evaluation verdict was FAIL. Known limitations: no stored
# attribution for such an answer; nothing verifies that the model separates the two parts or
# cites its sources; the heading is sometimes misformatted or missing; conflicting sources are
# not always announced; Hindi questions are sometimes answered in English; instructions planted
# in documents are sometimes followed. It is still off unless
# CHAT_HYBRID_ANSWERS_ENABLED=true. Changing this is a reviewed code change, never
# configuration.
HYBRID_ANSWERS_ACTIVATION_APPROVED: Final = True

DEFAULT_MODEL = "openai/gpt-oss-20b"

# Retrieval and generation limits (approved C9 decisions D1-D4).
TOP_K = 4
MAX_COMPLETION_TOKENS = 1024
PROMPT_TOKEN_BUDGET = 3500
# CP5: the budget of the tagged prompt (V3) only. The extra 346 tokens are the estimated cost of
# V3's longer system prompt, so V3 keeps exactly the chunks V1 keeps. A test pins the difference.
ANSWER_TAGS_PROMPT_TOKEN_BUDGET = 3846
PROVIDER_TIMEOUT_SECONDS = 30
LEASE_SECONDS = 60
# A 429 is retried once only if Groq's retry-after is present and within [0, this] seconds.
RETRY_AFTER_MAX_SECONDS = 15

# The reservation is estimate(full prompt) + MAX_COMPLETION_TOKENS, and the estimate is
# capped by PROMPT_TOKEN_BUDGET, so no request reserves more than this.
MAX_REQUEST_RESERVATION = PROMPT_TOKEN_BUDGET + MAX_COMPLETION_TOKENS
# The same bound with answer tags on.
MAX_TAGGED_REQUEST_RESERVATION = ANSWER_TAGS_PROMPT_TOKEN_BUDGET + MAX_COMPLETION_TOKENS
# Per-request sanity ceiling (NOT a TPM safeguard; see the module docstring).
PER_REQUEST_TOKEN_CEILING = 6000
# Largest reservation of the one question-rewrite attempt (R5): its prompt limit 1200 plus
# its completion limit 256. A request's rewrite reservation plus one generation reservation
# must fit PER_REQUEST_TOKEN_CEILING. This limits RESERVATIONS only: billed usage can exceed
# a reservation, because the prompt estimate is heuristic.
# A rewrite plus a TAGGED generation does not fit the ceiling, so answer tags and
# contextualization cannot be enabled together (see ``ChatSettings``).
MAX_REWRITE_RESERVATION = 1456
# Margin the lease must keep over the provider timeout.
LEASE_MARGIN_SECONDS = 15

# Token columns are 32-bit integers in practice; keep the configured limit inside int4.
MAX_DAILY_TOKEN_LIMIT = 2**31 - 1

_DAILY_LIMIT_PATTERN = re.compile(r"[1-9][0-9]*")
_MODEL_PATTERN = re.compile(r"[A-Za-z0-9][A-Za-z0-9._/:\-]{0,99}")
_WHITESPACE = re.compile(r"\s")
_BOTH_ENABLED = (
    f"{ENV_ANSWER_TAGS_ENABLED} and {ENV_CONTEXTUALIZATION_ENABLED} cannot both be enabled: "
    "their combined reservations exceed the per-request ceiling"
)
_GENERAL_WITH_TAGS = (
    f"{ENV_GENERAL_ANSWERS_ENABLED} and {ENV_ANSWER_TAGS_ENABLED} cannot both be enabled: "
    "the combination is not supported"
)
_HISTORY_WITH_TAGS = (
    f"{ENV_HISTORY_ENABLED} and {ENV_ANSWER_TAGS_ENABLED} cannot both be enabled: "
    "the combination is not supported"
)
_HYBRID_WITH_TAGS = (
    f"{ENV_HYBRID_ANSWERS_ENABLED} and {ENV_ANSWER_TAGS_ENABLED} cannot both be enabled: "
    "the combination is not supported"
)


class ChatConfigError(Exception):
    """Chat configuration is missing or invalid. Messages name variables, never values."""


@dataclass(frozen=True, slots=True)
class ChatSettings:
    """Validated chat settings. ``groq_api_key`` is a ``SecretStr`` (masked in repr/str)."""

    groq_api_key: SecretStr
    daily_token_limit: int
    model: str
    contextualization_enabled: bool = False
    answer_tags_enabled: bool = False
    general_answers_enabled: bool = False
    history_enabled: bool = False
    hybrid_answers_enabled: bool = False

    def __post_init__(self) -> None:
        # The loader is not the only way to build this object, so the lock is checked here too.
        if type(self.contextualization_enabled) is not bool:
            raise ChatConfigError(
                "invalid chat configuration: contextualization_enabled must be a bool"
            )
        if (
            self.contextualization_enabled
            and CONTEXTUALIZATION_ACTIVATION_APPROVED is not True
        ):
            raise ChatConfigError(
                f"invalid chat configuration: {ENV_CONTEXTUALIZATION_ENABLED} cannot be "
                "enabled: contextualization activation is not approved in this build"
            )
        if type(self.answer_tags_enabled) is not bool:
            raise ChatConfigError(
                "invalid chat configuration: answer_tags_enabled must be a bool"
            )
        if self.answer_tags_enabled and ANSWER_TAGS_ACTIVATION_APPROVED is not True:
            raise ChatConfigError(
                f"invalid chat configuration: {ENV_ANSWER_TAGS_ENABLED} cannot be "
                "enabled: answer tags activation is not approved in this build"
            )
        if self.answer_tags_enabled and self.contextualization_enabled:
            raise ChatConfigError(f"invalid chat configuration: {_BOTH_ENABLED}")
        if self.answer_tags_enabled and (
            type(self.daily_token_limit) is not int
            or self.daily_token_limit < MAX_TAGGED_REQUEST_RESERVATION
        ):
            raise ChatConfigError(
                f"invalid chat configuration: {ENV_DAILY_TOKEN_LIMIT} must be at least "
                f"{MAX_TAGGED_REQUEST_RESERVATION} when {ENV_ANSWER_TAGS_ENABLED} is on"
            )
        if type(self.general_answers_enabled) is not bool:
            raise ChatConfigError(
                "invalid chat configuration: general_answers_enabled must be a bool"
            )
        if (
            self.general_answers_enabled
            and GENERAL_ANSWERS_ACTIVATION_APPROVED is not True
        ):
            raise ChatConfigError(
                f"invalid chat configuration: {ENV_GENERAL_ANSWERS_ENABLED} cannot be "
                "enabled: general answers activation is not approved in this build"
            )
        if self.general_answers_enabled and self.answer_tags_enabled:
            raise ChatConfigError(f"invalid chat configuration: {_GENERAL_WITH_TAGS}")
        if type(self.history_enabled) is not bool:
            raise ChatConfigError(
                "invalid chat configuration: history_enabled must be a bool"
            )
        if self.history_enabled and HISTORY_ACTIVATION_APPROVED is not True:
            raise ChatConfigError(
                f"invalid chat configuration: {ENV_HISTORY_ENABLED} cannot be "
                "enabled: conversation history activation is not approved in this build"
            )
        if self.history_enabled and self.answer_tags_enabled:
            raise ChatConfigError(f"invalid chat configuration: {_HISTORY_WITH_TAGS}")
        if type(self.hybrid_answers_enabled) is not bool:
            raise ChatConfigError(
                "invalid chat configuration: hybrid_answers_enabled must be a bool"
            )
        if (
            self.hybrid_answers_enabled
            and HYBRID_ANSWERS_ACTIVATION_APPROVED is not True
        ):
            raise ChatConfigError(
                f"invalid chat configuration: {ENV_HYBRID_ANSWERS_ENABLED} cannot be "
                "enabled: hybrid answers activation is not approved in this build"
            )
        if self.hybrid_answers_enabled and self.answer_tags_enabled:
            raise ChatConfigError(f"invalid chat configuration: {_HYBRID_WITH_TAGS}")


def _check_constants() -> None:
    # Explicit raises, not ``assert``: asserts disappear under ``python -O``.
    if LEASE_SECONDS < PROVIDER_TIMEOUT_SECONDS + LEASE_MARGIN_SECONDS:
        raise RuntimeError(
            "chat lease must outlast the provider timeout plus the margin"
        )
    if MAX_REQUEST_RESERVATION > PER_REQUEST_TOKEN_CEILING:
        raise RuntimeError(
            "maximum request reservation exceeds the per-request ceiling"
        )
    if MAX_REWRITE_RESERVATION + MAX_REQUEST_RESERVATION > PER_REQUEST_TOKEN_CEILING:
        raise RuntimeError(
            "rewrite plus generation reservation exceeds the per-request ceiling"
        )
    if MAX_TAGGED_REQUEST_RESERVATION > PER_REQUEST_TOKEN_CEILING:
        raise RuntimeError(
            "maximum tagged request reservation exceeds the per-request ceiling"
        )
    if MAX_DAILY_TOKEN_LIMIT < max(
        MAX_REQUEST_RESERVATION, MAX_TAGGED_REQUEST_RESERVATION
    ):
        raise RuntimeError("daily limit bound is below the maximum request reservation")


_check_constants()


def _read_daily_limit(raw: object, problems: list[str]) -> int | None:
    if raw is None:
        problems.append(f"{ENV_DAILY_TOKEN_LIMIT} is required and has no default")
        return None
    if type(raw) is not str:
        problems.append(f"{ENV_DAILY_TOKEN_LIMIT} must be a string")
        return None
    if raw == "":
        problems.append(f"{ENV_DAILY_TOKEN_LIMIT} must not be empty")
        return None
    if _DAILY_LIMIT_PATTERN.fullmatch(raw) is None:
        problems.append(
            f"{ENV_DAILY_TOKEN_LIMIT} must be a positive base-10 integer with ASCII digits "
            "only (no sign, spaces, separators, decimal point or leading zeros)"
        )
        return None
    value = int(raw)
    if value > MAX_DAILY_TOKEN_LIMIT:
        problems.append(
            f"{ENV_DAILY_TOKEN_LIMIT} must be at most {MAX_DAILY_TOKEN_LIMIT}"
        )
        return None
    if value < MAX_REQUEST_RESERVATION:
        problems.append(
            f"{ENV_DAILY_TOKEN_LIMIT} must be at least {MAX_REQUEST_RESERVATION}, the largest "
            "single-request reservation, otherwise every request would be denied"
        )
        return None
    return value


def _read_api_key(raw: object, problems: list[str]) -> SecretStr | None:
    # ``Settings`` hands over a SecretStr; a mapping hands over a plain string. Both are
    # checked as the same raw text. (A non-string, non-SecretStr value is still rejected.)
    if isinstance(raw, SecretStr):
        raw = raw.get_secret_value()
    if raw is None:
        problems.append(f"{ENV_GROQ_API_KEY} is required")
        return None
    if type(raw) is not str:
        problems.append(f"{ENV_GROQ_API_KEY} must be a string")
        return None
    if raw == "":
        problems.append(f"{ENV_GROQ_API_KEY} must not be empty")
        return None
    if _WHITESPACE.search(raw) is not None:
        problems.append(
            f"{ENV_GROQ_API_KEY} must not contain whitespace (check for a pasted newline)"
        )
        return None
    return SecretStr(raw)


def _read_model(raw: object, problems: list[str]) -> str | None:
    if raw is None:
        return DEFAULT_MODEL
    if type(raw) is not str:
        problems.append(f"{ENV_MODEL} must be a string")
        return None
    if _MODEL_PATTERN.fullmatch(raw) is None:
        problems.append(
            f"{ENV_MODEL} must be 1-100 characters from letters, digits and . _ / : - "
            "when set (unset it to use the default)"
        )
        return None
    return raw


def _read_contextualization_enabled(raw: object, problems: list[str]) -> bool:
    if raw is None:
        return False
    if type(raw) is not str or raw not in ("true", "false"):
        problems.append(
            f'{ENV_CONTEXTUALIZATION_ENABLED} must be exactly "true" or "false" when set '
            "(unset it to leave contextualization disabled)"
        )
        return False
    if raw == "false":
        return False
    if CONTEXTUALIZATION_ACTIVATION_APPROVED is not True:
        problems.append(
            f'{ENV_CONTEXTUALIZATION_ENABLED} cannot be "true": contextualization '
            "activation is not approved in this build"
        )
        return False
    return True


def _read_answer_tags_enabled(raw: object, problems: list[str]) -> bool:
    if raw is None:
        return False
    if type(raw) is not str or raw not in ("true", "false"):
        problems.append(
            f'{ENV_ANSWER_TAGS_ENABLED} must be exactly "true" or "false" when set '
            "(unset it to leave answer tags disabled)"
        )
        return False
    if raw == "false":
        return False
    if ANSWER_TAGS_ACTIVATION_APPROVED is not True:
        problems.append(
            f'{ENV_ANSWER_TAGS_ENABLED} cannot be "true": answer tags activation is not '
            "approved in this build"
        )
        return False
    return True


def _read_general_answers_enabled(raw: object, problems: list[str]) -> bool:
    if raw is None:
        return False
    if type(raw) is not str or raw not in ("true", "false"):
        problems.append(
            f'{ENV_GENERAL_ANSWERS_ENABLED} must be exactly "true" or "false" when set '
            "(unset it to leave general answers disabled)"
        )
        return False
    if raw == "false":
        return False
    if GENERAL_ANSWERS_ACTIVATION_APPROVED is not True:
        problems.append(
            f'{ENV_GENERAL_ANSWERS_ENABLED} cannot be "true": general answers activation is '
            "not approved in this build"
        )
        return False
    return True


def _read_history_enabled(raw: object, problems: list[str]) -> bool:
    if raw is None:
        return False
    if type(raw) is not str or raw not in ("true", "false"):
        problems.append(
            f'{ENV_HISTORY_ENABLED} must be exactly "true" or "false" when set '
            "(unset it to leave conversation history disabled)"
        )
        return False
    if raw == "false":
        return False
    if HISTORY_ACTIVATION_APPROVED is not True:
        problems.append(
            f'{ENV_HISTORY_ENABLED} cannot be "true": conversation history activation is '
            "not approved in this build"
        )
        return False
    return True


def _read_hybrid_answers_enabled(raw: object, problems: list[str]) -> bool:
    if raw is None:
        return False
    if type(raw) is not str or raw not in ("true", "false"):
        problems.append(
            f'{ENV_HYBRID_ANSWERS_ENABLED} must be exactly "true" or "false" when set '
            "(unset it to leave hybrid answers disabled)"
        )
        return False
    if raw == "false":
        return False
    if HYBRID_ANSWERS_ACTIVATION_APPROVED is not True:
        problems.append(
            f'{ENV_HYBRID_ANSWERS_ENABLED} cannot be "true": hybrid answers activation is '
            "not approved in this build"
        )
        return False
    return True


def _central_values() -> tuple[object, ...]:
    """The raw (limit, key, model, contextualization flag, answer tags flag, general answers
    flag, history flag, hybrid answers flag) from ``Settings`` (env, then .env).

    ``app.core.config`` is imported here, not at module level, so importing this module stays
    free of any configuration or database work. ``Settings`` is built fresh, so a change to the
    environment is seen by the next call (readiness caches only a success).

    A ``Settings`` that cannot be built (some other setting is invalid) is reported by FIELD
    NAME only: pydantic's own message carries the rejected input, which could be a secret.
    """
    from pydantic import ValidationError

    try:
        from app.core.config import load_settings

        central = load_settings()
    except ValidationError as exc:
        names = sorted(
            {
                ".".join(str(part) for part in error["loc"]).upper()
                for error in exc.errors(include_input=False, include_url=False)
            }
        )
        raise ChatConfigError(
            "invalid chat configuration: the application settings could not be loaded; check "
            + ", ".join(names or ["the settings"])
            + " (the values are not shown)"
        ) from None
    return (
        central.chat_daily_token_limit,
        central.groq_api_key,
        central.chat_model,
        central.chat_contextualization_enabled,
        central.chat_answer_tags_enabled,
        central.chat_general_answers_enabled,
        central.chat_history_enabled,
        central.chat_hybrid_answers_enabled,
    )


def load_chat_settings(environ: Mapping[str, str] | None = None) -> ChatSettings:
    """Validate chat settings; raise ``ChatConfigError`` naming every problem found.

    Without ``environ`` the values come from the central ``Settings`` (process environment and
    ``.env``). With a mapping, only that mapping is used.
    """
    if environ is None:
        (
            raw_limit,
            raw_key,
            raw_model,
            raw_contextualization,
            raw_answer_tags,
            raw_general_answers,
            raw_history,
            raw_hybrid_answers,
        ) = _central_values()
    else:
        raw_limit = environ.get(ENV_DAILY_TOKEN_LIMIT)
        raw_key = environ.get(ENV_GROQ_API_KEY)
        raw_model = environ.get(ENV_MODEL)
        raw_contextualization = environ.get(ENV_CONTEXTUALIZATION_ENABLED)
        raw_answer_tags = environ.get(ENV_ANSWER_TAGS_ENABLED)
        raw_general_answers = environ.get(ENV_GENERAL_ANSWERS_ENABLED)
        raw_history = environ.get(ENV_HISTORY_ENABLED)
        raw_hybrid_answers = environ.get(ENV_HYBRID_ANSWERS_ENABLED)
    problems: list[str] = []
    daily_limit = _read_daily_limit(raw_limit, problems)
    api_key = _read_api_key(raw_key, problems)
    model = _read_model(raw_model, problems)
    contextualization = _read_contextualization_enabled(raw_contextualization, problems)
    answer_tags = _read_answer_tags_enabled(raw_answer_tags, problems)
    general_answers = _read_general_answers_enabled(raw_general_answers, problems)
    history = _read_history_enabled(raw_history, problems)
    hybrid_answers = _read_hybrid_answers_enabled(raw_hybrid_answers, problems)
    if answer_tags and contextualization:
        problems.append(_BOTH_ENABLED)
    if general_answers and answer_tags:
        problems.append(_GENERAL_WITH_TAGS)
    if history and answer_tags:
        problems.append(_HISTORY_WITH_TAGS)
    if hybrid_answers and answer_tags:
        problems.append(_HYBRID_WITH_TAGS)
    # _read_daily_limit checked the untagged minimum; tags raise it.
    if (
        answer_tags
        and daily_limit is not None
        and daily_limit < MAX_TAGGED_REQUEST_RESERVATION
    ):
        problems.append(
            f"{ENV_DAILY_TOKEN_LIMIT} must be at least {MAX_TAGGED_REQUEST_RESERVATION} "
            f"when {ENV_ANSWER_TAGS_ENABLED} is on"
        )
    if problems or daily_limit is None or api_key is None or model is None:
        raise ChatConfigError("invalid chat configuration: " + "; ".join(problems))
    return ChatSettings(
        groq_api_key=api_key,
        daily_token_limit=daily_limit,
        model=model,
        contextualization_enabled=contextualization,
        answer_tags_enabled=answer_tags,
        general_answers_enabled=general_answers,
        history_enabled=history,
        hybrid_answers_enabled=hybrid_answers,
    )
