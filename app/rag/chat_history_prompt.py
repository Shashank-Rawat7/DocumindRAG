"""Format earlier turns of a conversation for the answer prompt (CP4.1).

Pure functions: no database, provider or configuration. ``app/api/chat_deps.py`` is the only
caller, and only while conversation history is enabled; ``chat_prompt.add_history`` puts the
result into the prompt.

What is produced
----------------
At most ``HISTORY_MAX_TURNS`` of the newest turns, oldest first, each message between its own
delimiters under a one-line header. The same turns and budget always give the same text.

Budget
------
``token_budget`` (at most ``HISTORY_TOKEN_BUDGET``) bounds ``estimate_tokens`` of the WHOLE
block: header, delimiters and message text. ``estimate_tokens`` is the project's heuristic, not
a tokenizer, so this is a limit in estimator units and not a provider token limit.

Truncation
----------
1. Turns are taken newest first. A turn is included if it and every newer one fit with each
   turn (question and answer together) cut to at most ``HISTORY_MIN_TURN_TOKENS``. The first
   that does not fit ends the selection, so there is never a gap. At the default budget all of
   the newest 3 turns fit.
2. The remaining budget goes to the newest turn first, then to the next older one.
3. Whenever a turn is given tokens, minimum or remainder, its question and answer share them
   equally, and what one does not need goes to the other.
4. A message that is still too long keeps its start (about two thirds) and its end, with
   ``TRUNCATION_MARK`` between them. The cut is by character and may split a word, but not an
   inline or indented code span, which is dropped instead. A cut through a fenced block closes
   it before the mark and reopens it after. If no such cut fits, only the mark is left.

There is no relevance ranking: recency is the only measure of what to keep, and the middle of
a long message is what gets lost.

Untrusted text
--------------
Earlier questions AND earlier answers are untrusted. Before anything is measured or cut:

* a bracketed number ``[3]`` OUTSIDE Markdown code becomes ``(3)``, so no old citation marker
  can be copied as a citation of the current sources. Code, as ``chat_citations`` recognizes
  it (including that scanner's limitations), is left as it is;
* text shaped like a delimiter of this block (``USER``, ``ASSISTANT``) or of ``chat_prompt``
  (``SOURCE``, ``QUESTION``, ``ANSWER``) has its angle runs spaced out, in prose and in code.
  Other angle brackets are left as they are;
* a Markdown code fence left open is closed, whether or not the message is then truncated.
  The added line counts toward the budget.

Delimiters reduce prompt injection but do not prevent it.
"""

import logging
import re
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Final

# The private names below are imported on purpose: they are the project's one definition of
# what a citation marker and Markdown code are, and a copy could drift from the resolver.
from app.rag.chat_citations import (
    _MARKER,
    _closes_fence,
    _code_regions,
    _indent,
    _inside,
    _opening_fence,
)
from app.rag.chat_history import (
    HISTORY_MAX_TURNS,
    HISTORY_TOKEN_BUDGET,
    HistoryArgumentError,
    HistoryTurn,
)
from app.rag.chat_prompt import estimate_tokens

logger = logging.getLogger("documind")

HISTORY_MIN_TURN_TOKENS: Final = 40  # provisional, in estimator units
HISTORY_HEADER: Final = (
    "Earlier conversation, oldest first. It is context only, not a source.\n"
)
# A paragraph of its own: the blank lines end any list the start left open, so that indented
# code after the mark is still read as code.
TRUNCATION_MARK: Final = "\n\n[truncated]\n\n"

# The shapes of this module's delimiters and of ``chat_prompt``'s, loosely: any case, spacing,
# number, label or run length. ``chat_prompt`` writes its delimiters inline, so there is nothing
# to import; a test reads them from its source and fails if one is not matched here.
# The lookbehind starts a match only at the beginning of a run of "<": without it a long run
# costs quadratic time.
_FRAME_LIKE = re.compile(
    r"(?<!<)<{3,}\s*(?:END\s+)?"
    r"(?:(?:USER|ASSISTANT|SOURCE)(?:\s*[0-9]+)?|QUESTION|ANSWER(?:\s+[A-Za-z_]+)?)"
    r"\s*>{3,}",
    re.IGNORECASE,
)
_LEADING_BLANK_LINES = re.compile(r"\A(?:[^\S\r\n]*(?:\r\n|\r|\n))+")
_LINE_BREAK = re.compile(r"\r\n|\r|\n")


@dataclass(frozen=True, slots=True)
class FormattedHistory:
    """The history block and what went into it. The text is left out of ``repr``."""

    text: str = field(repr=False)  # "" when there is no history to add
    turn_count: int
    truncated_message_count: int
    estimated_tokens: int  # estimate_tokens(text)


NO_HISTORY: Final = FormattedHistory("", 0, 0, 0)


def _check_budget(token_budget: object) -> None:
    if type(token_budget) is not int or not 1 <= token_budget <= HISTORY_TOKEN_BUDGET:
        raise HistoryArgumentError(
            f"token_budget must be an int from 1 to {HISTORY_TOKEN_BUDGET}"
        )


def _neutralize_markers(text: str) -> str:
    """``text`` with every ``[n]`` outside Markdown code rewritten as ``(n)``."""
    regions = _code_regions(text)
    starts = [start for start, _ in regions]
    return _MARKER.sub(
        lambda found: (
            found[0] if _inside(found.start(), starts, regions) else f"({found[1]})"
        ),
        text,
    )


def _space_out(found: re.Match[str]) -> str:
    return re.sub(r"<{3,}|>{3,}", lambda run: " ".join(run[0]), found[0])


def _clean_message(turn: HistoryTurn, attribute: str) -> str:
    value = getattr(turn, attribute)
    if type(value) is not str or not value.strip():
        raise HistoryArgumentError(f"turns item.{attribute} must be a non-blank str")
    # Not strip(): the indentation of a first line can be what makes it code.
    value = _LEADING_BLANK_LINES.sub("", value).rstrip()
    value = _closed(_FRAME_LIKE.sub(_space_out, _neutralize_markers(value)))
    if value is None:  # a safeguard: never let an open fence through
        raise HistoryArgumentError(f"turns item.{attribute} has an unclosable fence")
    return value


def _clean_turns(turns: tuple | list) -> list[tuple[str, str]]:
    """Validate the turns and return their neutralized ``(question, answer)`` texts."""
    pairs = []
    previous_seq = None
    for turn in turns:
        if type(turn) is not HistoryTurn:
            raise HistoryArgumentError("turns item must be a HistoryTurn")
        if type(turn.user_seq) is not int:
            raise HistoryArgumentError("turns item.user_seq must be an int")
        if previous_seq is not None and turn.user_seq <= previous_seq:
            raise HistoryArgumentError("turns must have strictly increasing user_seq")
        previous_seq = turn.user_seq
        pairs.append(
            (
                _clean_message(turn, "user_content"),
                _clean_message(turn, "assistant_content"),
            )
        )
    return pairs


def _render(pairs: list[tuple[str, str]]) -> str:
    blocks = [HISTORY_HEADER]
    for number, (question, answer) in enumerate(pairs, start=1):
        for label, content in (("USER", question), ("ASSISTANT", answer)):
            blocks.append(
                f"<<<{label} {number}>>>\n{content}\n<<<END {label} {number}>>>\n"
            )
    return "".join(blocks)


@dataclass(frozen=True, slots=True)
class _Fence:
    """A fenced block of a message, as offsets into it."""

    start: int
    body_start: int  # after the opening line
    close_start: int | None  # the closing line, None if the block was never closed
    end: int
    opener: str
    closer: str


def _code_spans(text: str) -> tuple[list[_Fence], list[tuple[int, int]]]:
    """The fenced blocks of ``text``, and its other (inline and indented) code regions."""
    fences, others = [], []
    for start, end in _code_regions(text):
        lines = _LINE_BREAK.split(text[start:end])
        at_line_start = start == 0 or text[start - 1] in "\r\n"
        opened = _opening_fence(lines[0]) if at_line_start else None
        # A single indented line is either indented code or a fence opened inside a list and
        # not yet followed by anything. Only a fence would also take in a further line.
        indented = len(lines) == 1 and _indent(lines[0]) >= 4
        if indented and opened is not None:
            probe = _code_regions(text[:end] + "\nx")
            indented = not any(a == start and b > end for a, b in probe)
        if opened is None or indented:
            others.append((start, end))
            continue
        marks, column, quoted = opened
        prefix = lines[0][: len(lines[0]) - len(lines[0].lstrip(" \t>"))]
        quote = prefix if quoted else ""
        closer = quote + " " * max(column - len(quote), 0) + marks
        first_break = _LINE_BREAK.search(text, start, end)
        close_start = None
        if len(lines) > 1 and _closes_fence(lines[-1], marks, column, quoted):
            close_start = end - len(lines[-1])
        elif quoted and end < len(text):
            close_start = end  # the quote ended, and the fence with it
        fences.append(
            _Fence(
                start,
                first_break.end() if first_break else end,
                close_start,
                end,
                lines[0],
                closer,
            )
        )
    return fences, others


def _head(text: str, stop: int, fences: list, others: list) -> str:
    """``text[:stop]`` with no half code span and no open fence."""
    for start, end in others:
        if start < stop < end:
            return text[:start]
    for fence in fences:
        if fence.start < stop < fence.end or (
            stop == fence.end and fence.close_start is None
        ):
            if stop < fence.body_start:
                return text[: fence.start]
            if fence.close_start is not None:
                stop = min(stop, fence.close_start)
            return text[:stop].rstrip("\r\n") + "\n" + fence.closer
    return text[:stop]


def _tail(text: str, begin: int, fences: list, others: list) -> str:
    """``text[begin:]`` with no half code span, reopening a fence it starts inside."""
    for start, end in others:
        if start < begin < end:
            begin = end
    for fence in fences:
        if fence.start < begin < fence.end:
            if fence.close_start is not None and begin >= fence.close_start:
                return text[fence.end :]
            begin = max(begin, fence.body_start)
            if ">" in fence.closer and text[begin - 1] not in "\r\n":
                # a quoted line cut in the middle loses its ">" and would end the quote
                last = fence.end if fence.close_start is None else fence.close_start
                line_break = _LINE_BREAK.search(text, begin, last)
                if line_break is None:
                    return text[fence.end :]
                begin = line_break.end()
            return fence.opener + "\n" + text[begin:]
    return text[begin:]


def _closed(text: str) -> str | None:
    """``text`` with a last fence closed if needed, or None if a fence stays open."""
    for _ in range(2):
        open_fences = [f for f in _code_spans(text)[0] if f.close_start is None]
        if not open_fences:
            return text
        fence = open_fences[-1]
        if fence.end != len(text):
            return None
        text = text.rstrip("\r\n") + "\n" + fence.closer
    return None


def _truncate(text: str, cap: int) -> str:
    """``text`` if it costs at most ``cap``, otherwise a cut of it that does.

    Every candidate is checked for cost and for open fences, so the result never exceeds
    ``cap`` (which is at least the cost of the bare mark) and never has an open fence.
    """
    if estimate_tokens(text) <= cap:
        return text
    fences, others = _code_spans(text)
    best = TRUNCATION_MARK.strip()
    low, high = 1, len(text) - 1
    while low <= high:
        keep = (low + high) // 2
        tail_length = keep // 3
        head = _head(text, keep - tail_length, fences, others)
        tail = _tail(text, len(text) - tail_length, fences, others)
        candidate = head + TRUNCATION_MARK + tail
        if estimate_tokens(candidate) <= cap:
            candidate = _closed(candidate.rstrip())
            if candidate is not None:
                # A cut can change what the scanner reads as code, so look again.
                candidate = _neutralize_markers(candidate)
        else:
            candidate = None
        if candidate is not None and estimate_tokens(candidate) <= cap:
            best, low = candidate, keep + 1
        else:
            high = keep - 1
    return best


def _share(need_question: int, need_answer: int, tokens: int) -> tuple[int, int]:
    """Split ``tokens`` equally, giving what one side does not need to the other."""
    question = min(need_question, max(tokens // 2, tokens - need_answer))
    return question, min(need_answer, tokens - question)


def _allocate(
    pairs: list[tuple[str, str]], token_budget: int
) -> list[list[int]] | None:
    """A token cap for every message of ``pairs``, or None if even the minimum does not fit.

    The frame and the messages are estimated separately. Each estimate is rounded up, so their
    sum is never below the estimate of the rendered block.
    """
    costs = [[estimate_tokens(text) for text in pair] for pair in pairs]
    caps = [list(_share(*cost, HISTORY_MIN_TURN_TOKENS)) for cost in costs]
    frame = estimate_tokens(_render([("", "")] * len(pairs)))
    spare = token_budget - frame - sum(map(sum, caps))
    if spare < 0:
        return None
    for cost, cap in zip(reversed(costs), reversed(caps), strict=True):
        question, answer = _share(cost[0] - cap[0], cost[1] - cap[1], spare)
        cap[0] += question
        cap[1] += answer
        spare -= question + answer
    return caps


def format_history(
    turns: tuple[HistoryTurn, ...] | list[HistoryTurn] | None,
    *,
    token_budget: int = HISTORY_TOKEN_BUDGET,
) -> FormattedHistory:
    """The history block for the newest turns of ``turns`` (oldest first).

    ``None`` (the loader's "no such conversation") and no turns give ``NO_HISTORY``, as does a
    budget too small for even the newest turn. Only the newest ``HISTORY_MAX_TURNS`` are looked
    at. Malformed input raises ``HistoryArgumentError``, whose message holds no message text.
    The given turns are not modified.
    """
    _check_budget(token_budget)
    if turns is None:
        return NO_HISTORY
    if type(turns) not in (tuple, list):
        raise HistoryArgumentError("turns must be a tuple, a list or None")
    pairs = _clean_turns(turns[-HISTORY_MAX_TURNS:])
    for start in range(len(pairs)):  # the most turns that fit, newest kept
        kept = pairs[start:]
        caps = _allocate(kept, token_budget)
        if caps is not None:
            break
    else:
        return NO_HISTORY

    final = []
    truncated = 0
    for pair, cap in zip(kept, caps, strict=True):
        cut = tuple(map(_truncate, pair, cap))
        truncated += sum(new != old for new, old in zip(cut, pair, strict=True))
        final.append(cut)
    text = _render(final)
    return FormattedHistory(text, len(final), truncated, estimate_tokens(text))


def read_and_format_history(
    read_turns: Callable[[], tuple[HistoryTurn, ...] | list[HistoryTurn] | None],
    *,
    conversation_id: int,
    token_budget: int = HISTORY_TOKEN_BUDGET,
) -> FormattedHistory:
    """``format_history(read_turns())``, falling back to ``NO_HISTORY`` if either fails.

    Any ``Exception`` from the read or the formatting is logged as the conversation id and the
    error's class name only, never its message. An invalid ``token_budget`` is the caller's
    bug and raises before anything is read. ``read_turns`` must own its transaction (for
    example ``with db.begin():`` around ``load_recent_turns``), so that a database error is
    rolled back before it gets here.
    """
    _check_budget(token_budget)
    try:
        return format_history(read_turns(), token_budget=token_budget)
    except Exception as error:  # noqa: BLE001 - answer without history, never fail
        logger.warning(
            "chat history unavailable: conversation_id=%s error=%s",
            conversation_id if type(conversation_id) is int else None,
            type(error).__name__,
        )
        return NO_HISTORY
