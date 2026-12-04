"""Tagged answer parser and attribution rules (CP5 step 1). Pure: no database, no network."""

import pytest

from app.rag.chat_answer_tags import (
    ANSWER_FORMAT,
    CLAIMABLE_SOURCES,
    ELIGIBLE_SOURCES,
    AnswerSource,
    Attribution,
    AttributionIssue,
    ParsedAnswer,
    attribute_answer,
    parse_tagged_answer,
)

OPEN = "<<<ANSWER documents>>>"
CLOSE = "<<<END ANSWER>>>"


def wrap(body, source="documents", eol="\n"):
    return f"<<<ANSWER {source}>>>{eol}{body}{eol}{CLOSE}"


def assert_broken(raw, issue):
    parsed = parse_tagged_answer(raw)
    assert parsed == ParsedAnswer(text=raw, source=None, issue=issue)


# ---------- sound envelopes ----------


@pytest.mark.parametrize("source", ["documents", "general", "unknown"])
def test_each_claimable_source_is_parsed(source):
    parsed = parse_tagged_answer(wrap("Port 8000 [1].", source))
    assert parsed == ParsedAnswer("Port 8000 [1].", AnswerSource(source), None)


@pytest.mark.parametrize("eol", ["\n", "\r\n", "\r"])
def test_every_line_ending_is_accepted(eol):
    parsed = parse_tagged_answer(wrap(f"one{eol}two", eol=eol) + eol)
    assert parsed.source is AnswerSource.DOCUMENTS
    assert parsed.text == f"one{eol}two"


@pytest.mark.parametrize(
    "raw",
    [
        f"\n\n  \n{OPEN}\nbody\n{CLOSE}\n \t\n",
        f"{OPEN} \t\nbody\n{CLOSE}  ",
    ],
)
def test_blank_lines_around_and_trailing_spaces_on_tags_are_tolerated(raw):
    assert parse_tagged_answer(raw) == ParsedAnswer("body", AnswerSource.DOCUMENTS)


@pytest.mark.parametrize(
    "body",
    [
        "  leading spaces",
        "trailing spaces  \t",
        "\nblank first line",
        "blank last line\n",
        "\n\ntwo blank lines each side\n\n",
        "    indented code [9]\n\n    more",
        "```\r\ncode\r\n```",
        "mixed\r\nline\rendings\nhere",
        "हिन्दी उत्तर [1] 🙂",
        "line separator kept\x0bvt\x0cff",
        "non-breaking space",
    ],
)
def test_the_body_is_preserved_exactly(body):
    assert parse_tagged_answer(wrap(body)).text == body


def test_only_the_one_line_break_before_the_closing_tag_is_removed():
    raw = f"{OPEN}\r\nbody\r\n\r\n{CLOSE}"
    assert parse_tagged_answer(raw).text == "body\r\n"


@pytest.mark.parametrize(
    "body",
    [
        f"Write {OPEN} on the first line.",
        f"The `{CLOSE}` tag ends it.",
        f"> {OPEN}\n> {CLOSE}",
        f"- {CLOSE}",
        "<<<SOURCE 1>>>\nquoted\n<<<END SOURCE 1>>>",
        "<<<answer documents>>>",
        "<<<ANSWERS>>>",
        "< < <ANSWER documents> > >",
        "a << b >>> c",
    ],
)
def test_delimiter_like_text_that_is_not_a_tag_line_is_content(body):
    assert parse_tagged_answer(wrap(body)) == ParsedAnswer(body, AnswerSource.DOCUMENTS)


# ---------- broken envelopes: the raw answer is returned unchanged ----------


@pytest.mark.parametrize(
    "raw",
    [
        "",
        "   \r\n",
        "Port 8000 [1].",
        f"inline {OPEN} body {CLOSE}",
        "<<<answer documents>>>\nbody\n<<<end answer>>>",
        "```\n<<<ANSWERS documents>>>\n```",
    ],
)
def test_missing_envelope(raw):
    assert_broken(raw, AttributionIssue.MISSING_ENVELOPE)


@pytest.mark.parametrize(
    "raw",
    [
        f"<<<ANSWER documents>>\nbody\n{CLOSE}",
        f"<<<ANSWER>>>\nbody\n{CLOSE}",
        f"<<<ANSWER  documents>>>\nbody\n{CLOSE}",
        f"<<<ANSWER two words>>>\nbody\n{CLOSE}",
        f"  {OPEN}\nbody\n{CLOSE}",
        f"{OPEN} body\n{CLOSE}",
        f"{OPEN}body{CLOSE}",
        f"﻿{OPEN}\nbody\n{CLOSE}",
        f"{OPEN}\nbody\n<<<END ANSWER>>",
        f"{OPEN}\nbody\n  {CLOSE}",
        f"{OPEN}\nbody\n{CLOSE} done",
        f"body\n{CLOSE}",
        f"{CLOSE}\nbody\n{OPEN}",
    ],
)
def test_malformed_tag(raw):
    assert_broken(raw, AttributionIssue.MALFORMED_TAG)


@pytest.mark.parametrize(
    "raw",
    [
        OPEN,
        f"{OPEN}\nbody",
        f"{OPEN}\nbody {CLOSE}",
        f"{OPEN}\r\nbody\r\n<<<END",
    ],
)
def test_unclosed_envelope(raw):
    assert_broken(raw, AttributionIssue.UNCLOSED_ENVELOPE)


@pytest.mark.parametrize(
    "raw",
    [
        f"{OPEN}\n{OPEN}\nbody\n{CLOSE}",
        f"{OPEN}\nbody\n{CLOSE}\n{CLOSE}",
        wrap("a") + "\n" + wrap("b", "unknown"),
        wrap(f"```\n{OPEN}\n```"),
        wrap(f"~~~\n{CLOSE}\n~~~"),
        wrap(f"    {CLOSE}"),
        wrap("<<<ANSWER general>>>"),
        wrap("<<<END ANSWER>>"),
    ],
)
def test_duplicate_tag_even_inside_code(raw):
    assert_broken(raw, AttributionIssue.DUPLICATE_TAG)


@pytest.mark.parametrize(
    "raw",
    [
        "Here is the answer:\n" + wrap("body"),
        wrap("body") + "\nHope that helps.",
        "```\n" + wrap("body") + "\n```",
    ],
)
def test_text_outside_the_envelope(raw):
    assert_broken(raw, AttributionIssue.TEXT_OUTSIDE_ENVELOPE)


@pytest.mark.parametrize(
    "tag", ["Documents", "DOCUMENTS", "unlabelled", "hybrid", "documents,general"]
)
def test_unknown_tag(tag):
    assert_broken(wrap("body", tag), AttributionIssue.UNKNOWN_TAG)


@pytest.mark.parametrize(
    ("raw", "text"),
    [
        (f"{OPEN}\n{CLOSE}", ""),
        (f"{OPEN}\n\n{CLOSE}", ""),
        (f"{OPEN}\r\n  \t\r\n{CLOSE}", "  \t"),
        (f"{OPEN}\n\n\n{CLOSE}", "\n"),
    ],
)
def test_empty_or_blank_body_keeps_the_body_not_the_tags(raw, text):
    assert parse_tagged_answer(raw) == ParsedAnswer(
        text, None, AttributionIssue.EMPTY_BODY
    )


@pytest.mark.parametrize("value", [None, b"text", 1])
def test_parse_refuses_a_non_str(value):
    with pytest.raises(TypeError):
        parse_tagged_answer(value)


# ---------- attribution ----------


def attribute(source, valid=0, invalid=0, **kwargs):
    return attribute_answer(
        parse_tagged_answer(wrap("body", source)),
        citation_count=valid,
        invalid_marker_count=invalid,
        **kwargs,
    )


def test_eligibility_defaults_exclude_general():
    assert ELIGIBLE_SOURCES == {AnswerSource.DOCUMENTS, AnswerSource.UNKNOWN}
    assert CLAIMABLE_SOURCES == ELIGIBLE_SOURCES | {AnswerSource.GENERAL}


@pytest.mark.parametrize(
    ("source", "valid", "invalid", "label", "issue"),
    [
        ("documents", 1, 0, "documents", None),
        ("documents", 3, 0, "documents", None),
        ("documents", 0, 0, "unlabelled", "no_citation"),
        ("documents", 0, 1, "unlabelled", "invalid_citation"),
        ("documents", 2, 1, "unlabelled", "invalid_citation"),
        ("unknown", 0, 0, "unknown", None),
        ("unknown", 1, 0, "unlabelled", "unexpected_citation"),
        ("unknown", 0, 1, "unlabelled", "unexpected_citation"),
        ("general", 0, 0, "unlabelled", "source_not_eligible"),
        ("general", 1, 1, "unlabelled", "source_not_eligible"),
    ],
)
def test_attribution_with_today_s_eligibility(source, valid, invalid, label, issue):
    result = attribute(source, valid, invalid)
    assert result == Attribution(
        AnswerSource(label), None if issue is None else AttributionIssue(issue)
    )
    assert result.answer_format == ANSWER_FORMAT == "tags-v1"


@pytest.mark.parametrize(
    ("valid", "invalid", "label", "issue"),
    [
        (0, 0, AnswerSource.GENERAL, None),
        (1, 0, AnswerSource.UNLABELLED, AttributionIssue.UNEXPECTED_CITATION),
        (0, 1, AnswerSource.UNLABELLED, AttributionIssue.UNEXPECTED_CITATION),
    ],
)
def test_general_rules_when_a_caller_makes_it_eligible(valid, invalid, label, issue):
    result = attribute("general", valid, invalid, eligible_sources=CLAIMABLE_SOURCES)
    assert result == Attribution(label, issue)


@pytest.mark.parametrize(
    "raw",
    ["no tags", wrap("body", "hybrid"), f"{OPEN}\n{CLOSE}", f"{OPEN}\nbody"],
)
def test_a_parse_issue_wins_over_the_citation_counts(raw):
    parsed = parse_tagged_answer(raw)
    result = attribute_answer(parsed, citation_count=2, invalid_marker_count=2)
    assert result == Attribution(AnswerSource.UNLABELLED, parsed.issue)


@pytest.mark.parametrize("value", [-1, True, 1.0, None])
@pytest.mark.parametrize("name", ["citation_count", "invalid_marker_count"])
def test_attribution_refuses_bad_counts(name, value):
    counts = {"citation_count": 0, "invalid_marker_count": 0, name: value}
    with pytest.raises(ValueError):
        attribute_answer(parse_tagged_answer(wrap("body")), **counts)


def test_attribution_refuses_bad_arguments():
    with pytest.raises(TypeError):
        attribute_answer("text", citation_count=0, invalid_marker_count=0)
    with pytest.raises(ValueError):
        attribute("documents", 1, eligible_sources={AnswerSource.UNLABELLED})


@pytest.mark.parametrize(
    "value",
    [
        None,
        "documents",
        "",
        AnswerSource.DOCUMENTS,
        [AnswerSource.DOCUMENTS],
        [],
        (AnswerSource.DOCUMENTS,),
        {AnswerSource.DOCUMENTS: True},
    ],
)
def test_attribution_refuses_eligible_sources_that_are_not_a_set(value):
    with pytest.raises(TypeError, match="must be a set or frozenset"):
        attribute("documents", 1, eligible_sources=value)


@pytest.mark.parametrize(
    "value",
    [
        {"documents"},
        frozenset({"unknown"}),
        {AnswerSource.DOCUMENTS, "unknown"},
        {"hybrid"},
        {None},
        {1},
    ],
)
def test_attribution_refuses_members_that_are_not_answer_sources(value):
    with pytest.raises(TypeError, match="members must be AnswerSource"):
        attribute("documents", 1, eligible_sources=value)


@pytest.mark.parametrize("kind", [set, frozenset])
def test_attribution_accepts_sets_and_frozensets(kind):
    result = attribute("documents", 1, eligible_sources=kind({AnswerSource.DOCUMENTS}))
    assert result == Attribution(AnswerSource.DOCUMENTS)


def test_an_empty_eligible_set_accepts_no_source():
    result = attribute("documents", 1, eligible_sources=frozenset())
    assert result == Attribution(
        AnswerSource.UNLABELLED, AttributionIssue.SOURCE_NOT_ELIGIBLE
    )


def test_reason_codes_are_pinned():
    assert [issue.value for issue in AttributionIssue] == [
        "missing_envelope",
        "malformed_tag",
        "unclosed_envelope",
        "duplicate_tag",
        "text_outside_envelope",
        "unknown_tag",
        "empty_body",
        "source_not_eligible",
        "invalid_citation",
        "no_citation",
        "unexpected_citation",
    ]
