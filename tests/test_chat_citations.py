"""Tests for app/rag/chat_citations.py (C9.2): pure functions, no database, no network."""

import dataclasses
import json
import random
import re
from pathlib import Path

import pytest

from app.rag.chat_citations import (
    Citation,
    CitationInputError,
    CitationResult,
    _code_regions,
    resolve_citations,
)
from app.rag.chat_prompt import PromptSource, build_prompt
from app.rag.retrieval import RetrievedChunk


def make_chunk(
    chunk_id: int, text: str = "some text", *, score: float = 0.5
) -> RetrievedChunk:
    return RetrievedChunk(
        chunk_id=chunk_id,
        document_id=chunk_id + 1000,
        chunk_index=chunk_id,
        start_offset=0,
        end_offset=len(text),
        page_start=None,
        page_end=None,
        text=text,
        span_sha256="0" * 64,
        score=score,
        source_version=1,
        source_sha256="1" * 64,
    )


def sources_for(count: int, *, first_id: int = 101) -> tuple[PromptSource, ...]:
    return tuple(
        PromptSource(marker=i + 1, chunk=make_chunk(first_id + i)) for i in range(count)
    )


S3 = sources_for(3)


def returned_text(answer: str, sources=S3) -> str:
    return resolve_citations(answer, sources).text


class TestMappingToExactChunks:
    def test_markers_resolve_to_the_very_chunk_objects_rendered(self):
        result = resolve_citations("a [2] b [1] c [3]", S3)
        assert [c.marker for c in result.citations] == [2, 1, 3]
        assert result.citations[0].chunk is S3[1].chunk
        assert result.citations[1].chunk is S3[0].chunk
        assert result.citations[2].chunk is S3[2].chunk

    def test_round_trip_through_build_prompt_with_a_budget_dropped_chunk(self):
        retrieved = [make_chunk(i, "x" * 1500) for i in range(1, 6)]
        built = build_prompt("q?", retrieved, token_budget=1500)
        kept = len(built.sources)
        assert 0 < kept < len(retrieved)  # some retrieved chunks were dropped
        dropped_marker = kept + 1  # a number a model could invent for a dropped chunk
        answer = (
            " ".join(f"c [{n}]" for n in range(1, kept + 1)) + f" d [{dropped_marker}]."
        )
        result = resolve_citations(answer, built.sources)
        assert [c.marker for c in result.citations] == list(range(1, kept + 1))
        for citation in result.citations:
            assert citation.chunk is retrieved[citation.marker - 1]
        assert result.invalid_marker_count == 1
        assert result.text == answer  # the invalid marker stays in the text, uncited
        cited_ids = {c.chunk.chunk_id for c in result.citations}
        assert not cited_ids & set(built.dropped_chunk_ids)

    def test_mapping_follows_marker_position_not_chunk_ids_or_scores(self):
        a = make_chunk(900, score=0.1)
        b = make_chunk(5, score=0.99)
        sources = (PromptSource(1, a), PromptSource(2, b))
        result = resolve_citations("x [1] y [2]", sources)
        assert [c.chunk.chunk_id for c in result.citations] == [900, 5]
        assert result.citations[0].chunk is a
        assert result.citations[1].chunk is b

    def test_value_equal_chunks_keep_their_own_identity(self):
        first = make_chunk(1)
        twin = dataclasses.replace(first, chunk_id=2)
        sources = (PromptSource(1, first), PromptSource(2, twin))
        result = resolve_citations("[2] then [1]", sources)
        assert result.citations[0].chunk is twin
        assert result.citations[1].chunk is first

    def test_build_prompt_sources_feed_straight_in(self):
        chunks = [make_chunk(7, "alpha"), make_chunk(8, "beta")]
        built = build_prompt("q", chunks)
        result = resolve_citations("see [1] and [2].", built.sources)
        assert [c.chunk for c in result.citations] == chunks
        assert result.citations[0].chunk is chunks[0]


class TestSourceValidation:
    def test_no_sources_means_every_marker_is_invalid(self):
        result = resolve_citations("a [1] b [2].", ())
        assert result.text == "a [1] b [2]."
        assert result.citations == ()
        assert result.invalid_marker_count == 2
        assert result.only_invalid_markers is False

    @pytest.mark.parametrize(
        "bad",
        [
            None,
            "abc",
            [object()],
            [PromptSource(2, make_chunk(1))],
            [PromptSource(0, make_chunk(1))],
            [PromptSource(1, make_chunk(1)), PromptSource(3, make_chunk(2))],
            [PromptSource(2, make_chunk(2)), PromptSource(1, make_chunk(1))],
            [PromptSource(1, object())],
            [PromptSource(True, make_chunk(1))],
        ],
    )
    def test_malformed_sources_are_rejected(self, bad):
        with pytest.raises(CitationInputError):
            resolve_citations("a [1]", bad)

    @pytest.mark.parametrize("bad", [None, b"a [1]", 5, ["a"]])
    def test_answer_must_be_a_str(self, bad):
        with pytest.raises(CitationInputError):
            resolve_citations(bad, S3)

    def test_error_messages_never_contain_answer_text(self):
        secret = "SECRET-ANSWER-TEXT"
        with pytest.raises(CitationInputError) as info:
            resolve_citations(secret, [object()])
        assert secret not in str(info.value)

    def test_results_are_frozen(self):
        result = resolve_citations("a [1]", S3)
        assert isinstance(result, CitationResult)
        assert isinstance(result.citations[0], Citation)
        with pytest.raises(dataclasses.FrozenInstanceError):
            result.text = "x"  # type: ignore[misc]


class TestValidMarkers:
    def test_ordinals_follow_first_appearance_and_duplicates_collapse(self):
        result = resolve_citations("b [2] then a [1] and [2] again [1][3]", S3)
        assert [(c.ordinal, c.marker) for c in result.citations] == [
            (1, 2),
            (2, 1),
            (3, 3),
        ]
        assert result.invalid_marker_count == 0

    def test_valid_markers_are_byte_identical(self):
        answer = "x  [1]\t[2]\r\n[3] y [1]."
        assert returned_text(answer) == answer

    def test_no_markers(self):
        result = resolve_citations("There is nothing to cite.", S3)
        assert result.citations == ()
        assert result.text == "There is nothing to cite."
        assert result.invalid_marker_count == 0

    def test_valid_markers_beside_unicode_text_are_untouched(self):
        answer = "नमस्ते [1] 😀 और [2] 中文[3]。"
        assert returned_text(answer) == answer


class TestInvalidMarkers:
    @pytest.mark.parametrize(
        "answer",
        [
            "claim [9].",
            "claim [8] [9] more",
            "x [9][1]",
            "**bold [9]**",
            "    [9] indented\ncontinued [9]",
            "a [9]\r\nb",
            "[1] a [[9]1] b",
            "[1] a [1, [9]2] b",
            "दावा [9]।",
            "[9]",
            "  [9]  ",
            "  keep   all\tthis [9] \n",
        ],
    )
    def test_the_answer_is_never_changed(self, answer):
        assert returned_text(answer) == answer

    @pytest.mark.parametrize(
        "marker", ["[0]", "[00]", "[007]", "[01]", "[4]", "[10]", "[99]", "[999]"]
    )
    def test_invalid_markers_are_counted_and_not_cited(self, marker):
        result = resolve_citations(f"claim {marker}.", S3)
        assert result.text == f"claim {marker}."
        assert result.invalid_marker_count == 1
        assert result.citations == ()

    @pytest.mark.parametrize(
        "text",
        [
            "in [2020] we",
            "id [1000] here",
            "n [12345]",
            "see [a] and [ 1 ] and [1 ]",
            "pair [1, 2] and range [1-3]",
            "arabic [\u0663] and fullwidth [\uff11]",
            "empty [] brackets",
        ],
    )
    def test_non_markers_are_neither_cited_nor_counted(self, text):
        result = resolve_citations(text, ())
        assert result.text == text
        assert result.citations == ()
        assert result.invalid_marker_count == 0
        assert result.only_invalid_markers is False

    def test_a_mixed_answer_cites_only_its_valid_markers(self):
        answer = "in [2020] [1] and [9] and [01] and [3]."
        result = resolve_citations(answer, S3)
        assert result.text == answer
        assert [(c.ordinal, c.marker) for c in result.citations] == [(1, 1), (2, 3)]
        assert result.invalid_marker_count == 2
        assert result.only_invalid_markers is False

    def test_counts_every_invalid_occurrence(self):
        assert resolve_citations("a [8][9] [7] b [9]", S3).invalid_marker_count == 4

    def test_ordinary_text_that_looks_like_a_marker_is_counted_syntactically(self):
        """A documented limitation: the count is not a grounding measure."""
        answer = "arr[0] and arr[1], see Section [12]."
        result = resolve_citations(answer, S3)
        assert result.text == answer
        assert [c.marker for c in result.citations] == [1]
        assert result.invalid_marker_count == 2

    @pytest.mark.parametrize(
        "answer",
        [
            "[9]",
            "  [9]  ",
            "[0]\n[9] [007]\r\n",
            "\u00a0[9]\u2003",
            "[9][8]",
        ],
    )
    def test_only_invalid_markers_and_whitespace(self, answer):
        result = resolve_citations(answer, S3)
        assert result.only_invalid_markers is True
        assert result.text == answer and result.citations == ()

    @pytest.mark.parametrize(
        "answer",
        [
            "",
            "   ",
            "[9].",
            "Claim [9].",
            "[9] [1]",
            "[[9]1]",
            "`[1]` [9]",
            "```\n[9]\n```",
            "\t[9]",  # indented code is content, so it is published
            "    [9]",
            "    [1]",
            "[9]\n\n    [1]",
            "[1]",
            "# `[9]`",
            "[2020]",
        ],
    )
    def test_anything_else_is_not_only_invalid_markers(self, answer):
        assert resolve_citations(answer, S3).only_invalid_markers is False


class TestMarkdownCode:
    @pytest.mark.parametrize(
        "code",
        [
            "`arr[0] and x[1]`",
            "``a ` [9]``",
            "```\narr[0] = x[1]\n```",
            "~~~\narr[0] = x[1]\n~~~",
            "```python\narr[0]\n```",
            "````\n```\n[9]\n```\n````",
            "```\n[9] never closed",
            "    arr[0] = x[1]",
            "\t[9]",
            "> ```\n> arr[0]\n> ```",
            "1. ```\n   arr[0]\n   ```",
        ],
    )
    def test_markers_inside_code_are_neither_cited_nor_counted(self, code):
        result = resolve_citations(code, S3)
        assert result.text == code
        assert result.citations == ()
        assert result.invalid_marker_count == 0
        assert result.only_invalid_markers is False

    def test_markers_outside_code_still_count(self):
        answer = "use `arr[1]` here [9]:\n\n~~~\ndata[9]\n[1]\n~~~\nsee [2]."
        result = resolve_citations(answer, S3)
        assert result.text == answer
        assert [c.marker for c in result.citations] == [2]
        assert result.invalid_marker_count == 1

    def test_unmatched_backtick_is_literal_and_protects_nothing(self):
        assert resolve_citations("a ` [9] b", S3).invalid_marker_count == 1

    @pytest.mark.parametrize(
        ("text", "regions"),
        [
            ("a `b` c", [(2, 5)]),
            ("x\n```\ncode\n```\ny", [(2, 14)]),
            ("```\nnever closed\n", [(0, 17)]),
            ("a\n\n    b\n    c\n", [(3, 8), (9, 14)]),
            ("> ```\n> a\nb", [(0, 9)]),
            ("# a `b\nc `d", []),
            ("# use `x`\nplain", [(6, 9)]),
        ],
    )
    def test_code_regions_stop_before_the_final_line_break(self, text, regions):
        assert _code_regions(text) == regions


PARITY = json.loads(
    (
        Path(__file__).parents[1]
        / "frontend"
        / "src"
        / "test"
        / "citation_parity_cases.json"
    ).read_text(encoding="utf-8")
)


@pytest.mark.parametrize("case", PARITY["cases"], ids=lambda case: case["name"])
def test_parity_case(case):
    """The same table is checked against the frontend (citationText.test.js)."""
    answer = case["answer"]
    sources = sources_for(PARITY["sources"])
    regions = _code_regions(answer)
    decisions = []
    for match in re.finditer(r"\[([0-9]{1,3})\]", answer):
        raw, number = match[1], int(match[1])
        if any(start <= match.start() < end for start, end in regions):
            decision = "code"
        elif raw == str(number) and 1 <= number <= len(sources):
            decision = "valid"
        else:
            decision = "invalid"
        decisions.append([match[0], decision])
    assert decisions == case["markers"]

    result = resolve_citations(answer, sources)
    assert result.text == answer
    assert [c.marker for c in result.citations] == case["citations"]
    assert result.invalid_marker_count == sum(d == "invalid" for _, d in decisions)
    assert result.only_invalid_markers is case["only_invalid"]


class TestFuzzInvariants:
    """Random answers checked against a small independent oracle.

    Pieces that contain backticks are always surrounded by separators, fenced pieces stand on
    their own lines and no line starts with a space or a tab, so there is no indented code and
    a simple regex can serve as the oracle.
    """

    PIECES = (
        "word",
        "ünï",
        "नमस्ते",
        "中文",
        "😀",
        "text.",
        "a,",
        "(x)",
        '"q"',
        "-",
        "|",
        "*",
        "`code[9]`",
        "`[1]`",
        "\n```\nfence[8]\n```\n",
        "\n~~~\nfence[2]\n~~~\n",
    )
    SEPARATORS = (" ", "  ", "\t", "\n", "\r\n")
    MARKERS = (
        "[1]",
        "[2]",
        "[3]",
        "[4]",
        "[9]",
        "[0]",
        "[01]",
        "[10]",
        "[2020]",
        "[1, 2]",
    )
    MARKER = re.compile(r"\[([0-9]{1,3})\]")
    CODE = re.compile(r"(```.*?```|~~~.*?~~~|`[^`\n]*`)", flags=re.DOTALL)

    def build(self, rng: random.Random) -> str:
        parts = [rng.choice(self.SEPARATORS)]
        for _ in range(rng.randint(1, 14)):
            piece = (
                rng.choice(self.PIECES)
                if rng.random() < 0.55
                else rng.choice(self.MARKERS)
            )
            parts.append(piece)
            parts.append(rng.choice(self.SEPARATORS) if rng.random() < 0.8 else "")
            if "`" in piece and not parts[-1]:
                parts[-1] = " "
        text = "".join(parts)
        text = re.sub(r"(?<=[^\s`])(?=`)", " ", text)
        return re.sub(r"(?<![^\n])[ \t]+", "", text)

    def is_valid(self, raw: str) -> bool:
        return raw == str(int(raw)) and int(raw) in (1, 2, 3)

    def markers_outside_code(self, answer: str) -> list[str]:
        pieces = self.CODE.split(answer)  # odd indexes are code
        return [raw for piece in pieces[::2] for raw in self.MARKER.findall(piece)]

    def test_invariants_over_random_answers(self):
        rng = random.Random(12)
        for _ in range(3000):
            answer = self.build(rng)
            result = resolve_citations(answer, S3)
            found = self.markers_outside_code(answer)
            cited = list(dict.fromkeys(int(r) for r in found if self.is_valid(r)))
            invalid = [r for r in found if not self.is_valid(r)]

            assert result.text == answer
            assert [c.marker for c in result.citations] == cited
            assert result.invalid_marker_count == len(invalid)

            residue = self.CODE.split(answer)
            for index in range(0, len(residue), 2):
                residue[index] = self.MARKER.sub(
                    lambda m: m[0] if self.is_valid(m[1]) else "", residue[index]
                )
            assert result.only_invalid_markers is (
                bool(invalid) and not cited and not "".join(residue).strip()
            )
