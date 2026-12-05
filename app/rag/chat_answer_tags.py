"""Tagged answer envelope: parsing and source attribution (CP5): pure functions.

The chat pipeline uses it only when answer tags are enabled, which the activation lock in
``app.core.chat_config`` keeps off. It reads no database, settings or network.

The envelope
------------
    <<<ANSWER documents>>>
    body
    <<<END ANSWER>>>

The first non-blank line must be the opening tag and the last non-blank line the closing tag.
Both start in the first column, are case-sensitive and may have trailing spaces or tabs. Lines
end with LF, CRLF or CR. The body is everything between the two tag lines, minus the one line
break before the closing tag; nothing else in it is changed.

A line whose first non-space text is ``<<<ANSWER`` or ``<<<END ANSWER`` is a tag line wherever
it appears, Markdown code included. A second opening or closing line is therefore a duplicate:
an answer that quotes the format on a line of its own is downgraded rather than guessed at.
The same text later in a line is ordinary content.

When the envelope is broken, the parser returns the whole raw answer unchanged. What happens to
it is the caller's rule: see ``ENVELOPE_FAILURES``.

What an accepted label means
----------------------------
Only that the model claimed a source and the claim is consistent with its citation markers. It
is not evidence that the sources support the answer.
"""

from __future__ import annotations

import re
from collections.abc import Set as AbstractSet
from dataclasses import dataclass
from enum import Enum
from typing import Final

ANSWER_FORMAT: Final = "tags-v1"


class AnswerSource(str, Enum):
    DOCUMENTS = "documents"
    GENERAL = "general"
    UNKNOWN = "unknown"
    UNLABELLED = "unlabelled"  # the server's verdict only, never a model tag


class AttributionIssue(str, Enum):
    """Why an answer is ``unlabelled``. The values are stable: they are meant to be stored."""

    # envelope failures, found by parse_tagged_answer
    MISSING_ENVELOPE = "missing_envelope"  # no tag line at all
    MALFORMED_TAG = "malformed_tag"  # a tag line is wrong, unopened or out of order
    UNCLOSED_ENVELOPE = "unclosed_envelope"
    DUPLICATE_TAG = "duplicate_tag"
    TEXT_OUTSIDE_ENVELOPE = "text_outside_envelope"
    UNKNOWN_TAG = "unknown_tag"
    EMPTY_BODY = "empty_body"
    # claim failures, found by attribute_answer
    SOURCE_NOT_ELIGIBLE = "source_not_eligible"
    INVALID_CITATION = "invalid_citation"
    NO_CITATION = "no_citation"
    UNEXPECTED_CITATION = "unexpected_citation"


# Every issue parse_tagged_answer can report: there is no sound, non-empty envelope. The
# pipeline publishes nothing for these when answer tags are on, and the experiment scores them
# unpublishable. Claim failures are not here: their body is sound and is published unlabelled.
ENVELOPE_FAILURES: Final = frozenset(
    {
        AttributionIssue.MISSING_ENVELOPE,
        AttributionIssue.MALFORMED_TAG,
        AttributionIssue.UNCLOSED_ENVELOPE,
        AttributionIssue.DUPLICATE_TAG,
        AttributionIssue.TEXT_OUTSIDE_ENVELOPE,
        AttributionIssue.UNKNOWN_TAG,
        AttributionIssue.EMPTY_BODY,
    }
)

# What a model's tag may name.
CLAIMABLE_SOURCES: Final = frozenset(
    {AnswerSource.DOCUMENTS, AnswerSource.GENERAL, AnswerSource.UNKNOWN}
)
# What today's document-only pipeline may accept: there is no general-knowledge answering.
ELIGIBLE_SOURCES: Final = frozenset({AnswerSource.DOCUMENTS, AnswerSource.UNKNOWN})

# One line with its line break (CRLF, CR or LF), or the unterminated last line. Not
# str.splitlines(), which also breaks on characters such as U+2028.
_LINE = re.compile(r"[^\r\n]*(?:\r\n|\r|\n)|[^\r\n]+$")
_TAG_LINE = re.compile(r"[ \t]*<<<(END )?ANSWER(?![A-Za-z0-9_])")
_OPENING = re.compile(r"<<<ANSWER ([^\s<>]+)>>>[ \t]*")
_CLOSING = re.compile(r"<<<END ANSWER>>>[ \t]*")
_FINAL_BREAK = re.compile(r"(?:\r\n|\r|\n)\Z")


@dataclass(frozen=True, slots=True)
class ParsedAnswer:
    """``text`` is the body of a sound envelope, otherwise the raw answer.

    Exactly one of ``source`` and ``issue`` is set.
    """

    text: str
    source: AnswerSource | None = None
    issue: AttributionIssue | None = None


@dataclass(frozen=True, slots=True)
class Attribution:
    """The server's label. ``attribution_issue`` is set exactly when it is ``unlabelled``."""

    answer_source: AnswerSource
    attribution_issue: AttributionIssue | None = None
    answer_format: str = ANSWER_FORMAT


def parse_tagged_answer(raw: str) -> ParsedAnswer:
    """Split a model answer into its envelope's source and body. Deterministic.

    An empty or blank body has the issue ``empty_body`` and keeps the body (not the raw
    answer) as ``text``, so a caller's blank-answer check still applies to it.
    """
    if type(raw) is not str:
        raise TypeError("raw must be a str")

    def broken(issue: AttributionIssue) -> ParsedAnswer:
        return ParsedAnswer(text=raw, issue=issue)

    lines = list(_LINE.finditer(raw))
    bodies = [line[0].rstrip("\r\n") for line in lines]
    openings: list[int] = []
    closings: list[int] = []
    for index, body in enumerate(bodies):
        found = _TAG_LINE.match(body)
        if found:
            (closings if found[1] else openings).append(index)

    # The order of these checks decides which code a doubly broken answer gets.
    if not openings and not closings:
        return broken(AttributionIssue.MISSING_ENVELOPE)
    if len(openings) > 1 or len(closings) > 1:
        return broken(AttributionIssue.DUPLICATE_TAG)
    if not openings:
        return broken(AttributionIssue.MALFORMED_TAG)
    opening = openings[0]
    opened = _OPENING.fullmatch(bodies[opening])
    if opened is None:
        return broken(AttributionIssue.MALFORMED_TAG)
    if not closings:
        return broken(AttributionIssue.UNCLOSED_ENVELOPE)
    closing = closings[0]
    if closing < opening or _CLOSING.fullmatch(bodies[closing]) is None:
        return broken(AttributionIssue.MALFORMED_TAG)
    filled = [index for index, body in enumerate(bodies) if body.strip(" \t")]
    if opening != filled[0] or closing != filled[-1]:
        return broken(AttributionIssue.TEXT_OUTSIDE_ENVELOPE)
    source = next((s for s in CLAIMABLE_SOURCES if s.value == opened[1]), None)
    if source is None:
        return broken(AttributionIssue.UNKNOWN_TAG)

    between = raw[lines[opening].end() : lines[closing].start()]
    text = _FINAL_BREAK.sub("", between)
    if not text.strip():
        return ParsedAnswer(text=text, issue=AttributionIssue.EMPTY_BODY)
    return ParsedAnswer(text=text, source=source)


def _check_count(name: str, value: object) -> None:
    # type() rather than isinstance(): bool is a subclass of int.
    if type(value) is not int or value < 0:
        raise ValueError(f"{name} must be a non-negative int")


def _check_eligible(eligible_sources: object) -> None:
    # A real set only: a str or list would also answer ``in``. Members are checked by type
    # because AnswerSource is a str enum, so the plain string "documents" equals the member.
    if not isinstance(eligible_sources, AbstractSet):
        raise TypeError("eligible_sources must be a set or frozenset")
    if not all(type(source) is AnswerSource for source in eligible_sources):
        raise TypeError("eligible_sources members must be AnswerSource values")
    if not eligible_sources <= CLAIMABLE_SOURCES:
        raise ValueError("eligible_sources may contain only claimable sources")


def attribute_answer(
    parsed: ParsedAnswer,
    *,
    citation_count: int,
    invalid_marker_count: int,
    eligible_sources: AbstractSet[AnswerSource] = ELIGIBLE_SOURCES,
) -> Attribution:
    """Accept the claimed source or downgrade it to ``unlabelled``. Never rejects an answer.

    The counts are those of ``resolve_citations`` run on ``parsed.text``: valid citations,
    and invalid markers outside code. The first rule that applies wins: an envelope issue, an
    ineligible source, then the citation rule of the claimed source.
    """
    if type(parsed) is not ParsedAnswer:
        raise TypeError("parsed must be a ParsedAnswer")
    _check_count("citation_count", citation_count)
    _check_count("invalid_marker_count", invalid_marker_count)
    _check_eligible(eligible_sources)

    def unlabelled(issue: AttributionIssue) -> Attribution:
        return Attribution(AnswerSource.UNLABELLED, issue)

    if parsed.issue is not None:
        return unlabelled(parsed.issue)
    source = parsed.source
    if source not in eligible_sources:
        return unlabelled(AttributionIssue.SOURCE_NOT_ELIGIBLE)
    if source is AnswerSource.DOCUMENTS:
        if invalid_marker_count:
            return unlabelled(AttributionIssue.INVALID_CITATION)
        if not citation_count:
            return unlabelled(AttributionIssue.NO_CITATION)
    elif citation_count or invalid_marker_count:
        return unlabelled(AttributionIssue.UNEXPECTED_CITATION)
    return Attribution(source)
