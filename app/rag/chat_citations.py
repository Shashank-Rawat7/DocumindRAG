"""Citation extraction, validation and mapping for chat answers (C9.2): pure functions.

The mapping rule
----------------
``resolve_citations`` takes the ``PromptSource`` tuple that ``build_prompt`` produced. A
marker ``[n]`` in the answer is valid only if ``n`` is one of the sources actually rendered
into the prompt, and it resolves to the very ``RetrievedChunk`` object held by that source.
Nothing is reconstructed from chunk ids, scores or the original retrieval list, so a chunk
that was retrieved but dropped for budget can never be cited.

What counts as a marker
-----------------------
Only an exact ``[n]`` with one to three ASCII digits, outside Markdown code. ``[2020]``
(four digits), ``[1, 2]``, ``[1-3]`` and ``[a]`` are ordinary text. A marker is valid iff it
has no leading zero and ``1 <= n <= k`` for ``k`` rendered sources; every other marker
(``[0]``, ``[007]``, ``[9]`` with three sources) is invalid.

The answer is never changed
---------------------------
The returned text is the answer itself. No marker is removed, rewritten or moved: an invalid
marker stays in the text, gets no citation and is only counted. The count is purely
syntactic. It can include ordinary text that looks like a marker (``Section [12]``), and a
valid-looking index such as ``arr[1]`` outside code is recorded as a citation, so it is not
a measure of grounding or hallucination. ``only_invalid_markers`` is true when the answer is
nothing but invalid markers outside code and whitespace; the caller decides what that means.
Markers inside code are content, so ``[9]`` alone is marker-only but an indented ``    [9]``,
or ``[9]`` followed by an indented code line, is not.

Markdown code
-------------
Markers inside code are literal: neither citations nor counted. The scanner covers:

* inline code: a backtick run closes at the next run of the same length within the same
  block (a heading line is a block of its own); a run with no closing run is literal text;
* fenced blocks opened by three or more backticks or tildes, also directly after a list item
  marker or inside a block quote; the closing fence uses the same character and is at least
  as long. An unclosed fence protects the rest of the answer, and a quoted fence ends where
  the quote ends;
* indented code: a line indented four or more columns at the start of the answer, after a
  blank line, a heading or a closed fence, or after another indented code line, when no list
  is open.

This is not a CommonMark parser. Known limitations: indented code inside lists and block
quotes is read as prose; escaped backticks, HTML blocks and nested containers are not
interpreted; a thematic break such as ``- - -`` is taken for a list item.
``frontend/src/citationText.js`` implements the same rules, and
``frontend/src/test/citation_parity_cases.json`` holds the decisions both must reach:
change them together.
"""

from __future__ import annotations

import bisect
import re
from collections.abc import Sequence
from dataclasses import dataclass

from app.rag.chat_prompt import PromptSource
from app.rag.retrieval import RetrievedChunk

_MARKER = re.compile(r"\[([0-9]{1,3})\]")

# One line with its line break (CRLF, CR or LF), or the unterminated last line.
_LINE = re.compile(r"[^\r\n]*(?:\r\n|\r|\n)|[^\r\n]+$")
_QUOTE = re.compile(r"[ \t]*(?:>[ \t]*)+")
_LIST_ITEM = re.compile(r"[ \t]*(?:[-+*]|[0-9]{1,9}[.)])(?:[ \t]+|$)")
_HEADING = re.compile(r" {0,3}#{1,6}(?:[ \t]|$)")
_FENCE = re.compile(r"(`{3,}|~{3,})(.*)")


class CitationInputError(Exception):
    """The answer or the sources are malformed. Messages never contain answer text."""


@dataclass(frozen=True, slots=True)
class Citation:
    """A valid marker: ``chunk`` is the object rendered as source ``marker``."""

    ordinal: int  # 1-based, order of first appearance in the answer
    marker: int  # the n in [n]
    chunk: RetrievedChunk


@dataclass(frozen=True, slots=True)
class CitationResult:
    text: str  # the answer, unchanged
    citations: tuple[Citation, ...]  # distinct valid markers, by first appearance
    invalid_marker_count: int  # syntactically invalid marker occurrences outside code
    # nothing but invalid markers outside code and whitespace (code counts as content)
    only_invalid_markers: bool = False


def _check_sources(sources: object) -> dict[int, PromptSource]:
    if type(sources) not in (list, tuple):
        raise CitationInputError("sources must be a list or tuple of PromptSource")
    by_marker: dict[int, PromptSource] = {}
    for expected, source in enumerate(sources, start=1):
        if type(source) is not PromptSource:
            raise CitationInputError("every source must be a PromptSource")
        if type(source.marker) is not int or source.marker != expected:
            raise CitationInputError("source markers must be 1..k in order")
        if type(source.chunk) is not RetrievedChunk:
            raise CitationInputError("every source must hold a RetrievedChunk")
        by_marker[source.marker] = source
    return by_marker


def _backtick_spans(text: str, start: int, end: int) -> list[tuple[int, int]]:
    """Half-open spans of inline code within the block ``text[start:end]``."""
    regions: list[tuple[int, int]] = []
    index = start
    while index < end:
        if text[index] != "`":
            index += 1
            continue
        run_end = index
        while run_end < end and text[run_end] == "`":
            run_end += 1
        run_length = run_end - index
        closing_end = -1
        cursor = run_end
        while cursor < end:
            if text[cursor] != "`":
                cursor += 1
                continue
            candidate_end = cursor
            while candidate_end < end and text[candidate_end] == "`":
                candidate_end += 1
            if candidate_end - cursor == run_length:
                closing_end = candidate_end
                break
            cursor = candidate_end
        if closing_end == -1:
            index = run_end
            continue
        regions.append((index, closing_end))
        index = closing_end
    return regions


def _indent(line: str) -> int:
    """The width of the leading whitespace, with tab stops every four columns."""
    width = 0
    for char in line:
        if char == " ":
            width += 1
        elif char == "\t":
            width += 4 - width % 4
        else:
            break
    return width


def _opening_fence(body: str) -> tuple[str, int, bool] | None:
    """``(fence run, its column, inside a quote)`` if the line opens a fenced block."""
    quote = _QUOTE.match(body)
    at = quote.end() if quote else 0
    item = _LIST_ITEM.match(body, at)
    at = item.end() if item else at
    while at < len(body) and body[at] in " \t":
        at += 1
    found = _FENCE.match(body, at)
    # a backtick fence may not have a backtick after it: that line is inline code
    if not found or (found[1][0] == "`" and "`" in found[2]):
        return None
    return found[1], at, quote is not None


def _closes_fence(body: str, marks: str, column: int, quoted: bool) -> bool:
    quote = _QUOTE.match(body) if quoted else None
    at = quote.end() if quote else 0
    while at < len(body) and body[at] in " \t":
        at += 1
    rest = body[at:].rstrip(" \t")
    return at <= column + 3 and len(rest) >= len(marks) and set(rest) == {marks[0]}


def _code_regions(text: str) -> list[tuple[int, int]]:
    """Half-open spans of inline, fenced and indented code, in order (see the module text)."""
    regions: list[tuple[int, int]] = []
    fence: tuple[str, int, bool] | None = None
    fence_start = fence_end = 0
    prose_start: int | None = None  # start of the block being searched for inline code
    can_indent = True  # an indented line here starts or continues indented code
    in_list = False

    def end_prose(end: int) -> None:
        nonlocal prose_start
        if prose_start is not None:
            regions.extend(_backtick_spans(text, prose_start, end))
            prose_start = None

    for line in _LINE.finditer(text):
        body = line[0].rstrip("\r\n")
        start = line.start()
        end = start + len(body)  # a region never includes the final line break
        if fence is not None:
            marks, column, quoted = fence
            if not quoted or _QUOTE.match(body):
                fence_end = end
                if _closes_fence(body, marks, column, quoted):
                    regions.append((fence_start, fence_end))
                    fence = None
                    can_indent = True
                continue
            # the quote ended, and the fence with it: this line is read normally
            regions.append((fence_start, fence_end))
            fence = None
            can_indent = False
        if body.strip(" \t") == "":
            end_prose(start)
            can_indent = True
            continue
        width = _indent(body)
        if width >= 4 and can_indent and not in_list:
            end_prose(start)
            regions.append((start, end))
            continue
        opened = _opening_fence(body)
        if opened:
            end_prose(start)
            fence = opened
            fence_start, fence_end = start, end
            if _LIST_ITEM.match(body):
                in_list = True
            elif width == 0:
                in_list = False
            continue
        item = _LIST_ITEM.match(body)
        if item:
            in_list = True
        elif width == 0 and can_indent:
            in_list = False
        if _HEADING.match(body):
            # a heading is a block of its own: its backticks pair only with each other
            end_prose(start)
            regions.extend(_backtick_spans(text, start, end))
            can_indent = True
            continue
        if item:
            end_prose(start)
        if prose_start is None:
            prose_start = start
        can_indent = False
    if fence is not None:
        regions.append((fence_start, len(text)))
    else:
        end_prose(len(text))
    return regions


def _inside(position: int, starts: list[int], regions: list[tuple[int, int]]) -> bool:
    slot = bisect.bisect_right(starts, position) - 1
    return slot >= 0 and position < regions[slot][1]


def _is_valid(raw: str, by_marker: dict[int, PromptSource]) -> bool:
    """The digits of a marker: no leading zero, and the number of a rendered source."""
    number = int(raw)
    return raw == str(number) and number in by_marker


def resolve_citations(answer: str, sources: Sequence[PromptSource]) -> CitationResult:
    """Validate the answer's ``[n]`` markers against ``sources`` and resolve them."""
    if type(answer) is not str:
        raise CitationInputError("answer must be a str")
    by_marker = _check_sources(sources)

    regions = _code_regions(answer)
    starts = [start for start, _ in regions]

    citations: list[Citation] = []
    seen_markers: set[int] = set()
    invalid_spans: list[tuple[int, int]] = []

    for match in _MARKER.finditer(answer):
        if _inside(match.start(), starts, regions):
            continue
        raw = match.group(1)
        number = int(raw)
        if _is_valid(raw, by_marker):
            if number not in seen_markers:
                seen_markers.add(number)
                citations.append(
                    Citation(
                        ordinal=len(citations) + 1,
                        marker=number,
                        chunk=by_marker[number].chunk,
                    )
                )
            continue
        invalid_spans.append(match.span())

    # The answer without its invalid markers outside code: inspected, never returned. Valid
    # markers and all code stay in it, so it is blank only for a marker-only answer.
    rest: list[str] = []
    cursor = 0
    for start, end in invalid_spans:
        rest.append(answer[cursor:start])
        cursor = end
    rest.append(answer[cursor:])

    return CitationResult(
        text=answer,
        citations=tuple(citations),
        invalid_marker_count=len(invalid_spans),
        only_invalid_markers=bool(invalid_spans) and not "".join(rest).strip(),
    )
