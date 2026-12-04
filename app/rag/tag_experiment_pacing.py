"""CP5 step 3: request pacing for the experiment runner. Pure functions.

Every count here is a RESERVATION: the estimated prompt tokens plus the completion cap, or
the reported usage when that is larger. The estimate is the heuristic of ``chat_prompt``,
not a tokenizer, and can be low; ``DEFAULT_TPM_LIMIT`` leaves 10% under the published limit.
Only this journal is counted: other applications, users or output directories sharing the
provider organization are invisible.

Times are integer milliseconds since the epoch, written as UTC with a ``Z``.
"""

from __future__ import annotations

import math
import re
from collections.abc import Callable, Mapping, Sequence
from datetime import datetime, timedelta, timezone
from typing import Any, Final

from app.rag.evaluation.rag_run_controls import MIN_CALL_INTERVAL_SECONDS

MIN_INTERVAL_MS: Final = int(MIN_CALL_INTERVAL_SECONDS * 1000)
MINUTE_MS: Final = 60_000
DAY_MS: Final = 86_400_000
# Published for the model on 2026-12-04; the account's Limits page is authoritative.
PUBLISHED_TPM: Final = 8_000
PUBLISHED_TPD: Final = 200_000
DEFAULT_TPM_LIMIT: Final = 7_200

_EPOCH: Final = datetime(1970, 1, 1, tzinfo=timezone.utc)  # noqa: UP017 - 3.10
_TIME: Final = re.compile(
    r"[0-9]{4}-[0-9]{2}-[0-9]{2}T[0-9]{2}:[0-9]{2}:[0-9]{2}\.[0-9]{3}Z"
)

# One reserved call: [start in milliseconds, tokens counted], oldest first.
Ledger = list[list[int]]


def now_ms(clock: Callable[[], float]) -> int:
    # Rounded up: a recorded start must never look older than it is.
    return math.ceil(clock() * 1000)


def format_time(ms: int) -> str:
    moment = _EPOCH + timedelta(milliseconds=ms)
    return f"{moment:%Y-%m-%dT%H:%M:%S}.{ms % 1000:03d}Z"


def parse_time(value: object) -> int:
    """Only the exact form ``format_time`` writes. Raises ``ValueError``."""
    if type(value) is not str or not _TIME.fullmatch(value):
        raise ValueError("not a UTC timestamp")
    moment = datetime.strptime(value, "%Y-%m-%dT%H:%M:%S.%fZ")
    moment = moment.replace(tzinfo=timezone.utc)  # noqa: UP017 - 3.10
    return (moment - _EPOCH) // timedelta(milliseconds=1)


def ledger_of(events: Sequence[Mapping[str, Any]]) -> Ledger:
    """From VALIDATED events: a result directly follows its own start."""
    ledger: Ledger = []
    for event in events:
        if event["event"] == "call_started":
            ledger.append([parse_time(event["at"]), event["reserved"]])
        else:
            settle(ledger, event["charged"])
    return ledger


def settle(ledger: Ledger, charged: int) -> None:
    """A result never lowers what was reserved; a larger count raises it."""
    ledger[-1][1] = max(ledger[-1][1], charged)


def used(ledger: Ledger, now: int, span: int) -> int:
    """Tokens of the calls started less than ``span`` before ``now``."""
    return sum(tokens for start, tokens in ledger if now - start < span)


def wait_ms(ledger: Ledger, now: int, reserved: int, tpm_limit: int) -> int:
    """How long until a call may start: 14 s after the last one, and room in the rolling
    60 seconds. The daily budget is not waited for."""
    if reserved > tpm_limit:
        raise ValueError("the call alone exceeds the per-minute limit")
    earliest = max(now, ledger[-1][0] + MIN_INTERVAL_MS) if ledger else now
    for start, _ in ledger:
        if used(ledger, earliest, MINUTE_MS) + reserved <= tpm_limit:
            break
        earliest = max(earliest, start + MINUTE_MS)
    return earliest - now


def simulate(
    reservations: Sequence[int], tpm_limit: int, daily_budget: int
) -> tuple[int, int] | None:
    """For the dry run: (seconds of pacing, separate 24-hour budget windows needed),
    assuming replies take no time and nothing fails. ``None`` if a call can never fit."""
    if any(r > tpm_limit or r > daily_budget for r in reservations):
        return None
    ledger: Ledger = []
    now = waited = in_window = 0
    windows = 1
    for reserved in reservations:
        if in_window + reserved > daily_budget:
            windows, in_window, ledger = windows + 1, 0, []
        wait = wait_ms(ledger, now, reserved, tpm_limit)
        now, waited = now + wait, waited + wait
        ledger.append([now, reserved])
        in_window += reserved
    return round(waited / 1000), windows
