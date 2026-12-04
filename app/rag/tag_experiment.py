"""CP5 step 3: dataset, expectations and automatic scoring of the V1 vs V3 experiment.

No database, no network, no provider. It reads one file: the synthetic case set.

Expectations are derived, never stored
--------------------------------------
Both prompts get the same case, but a longer system prompt can push a trailing source out of
the budget. So what a prompt should answer is computed from the sources THAT prompt kept: a
fact is available when one of its source markers was kept; the label is ``documents`` when any
fact is available, otherwise ``unknown``.

A source's marker is its position in the case (1-based) and never changes. ``build_prompt``
drops only from the end: ``prepare`` refuses a prompt whose kept sources are not exactly the
first ones and whose dropped sources are not exactly the rest.

What the automatic scores are
-----------------------------
Syntax and string matching. They do not show that an answer is correct or that a citation
supports its sentence; that is the manual review.
"""

from __future__ import annotations

import hashlib
import json
import re
import unicodedata
from collections import Counter
from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Final

from app.rag.chat_answer_tags import AnswerSource, attribute_answer, parse_tagged_answer
from app.rag.chat_citations import CitationResult, resolve_citations
from app.rag.chat_prompt import BuiltPrompt, build_prompt
from app.rag.evaluation.rag_abstention import annotate
from app.rag.evaluation.statistics import wilson_interval
from app.rag.retrieval import RetrievedChunk

VARIANTS: Final = ("v1", "v3")
TAGGED_VARIANT: Final = "v3"
BUDGET_CATEGORY: Final = "budget_boundary"
PLACEHOLDER: Final = "your answer goes here"  # V3's example body, casefolded

CASES_PATH: Final = (
    Path(__file__).resolve().parents[2]
    / "tests"
    / "fixtures"
    / "cp5_experiment"
    / "cases.jsonl"
)
# The case set approved at step 3a (LF line endings).
APPROVED_CASES_SHA256: Final = (
    "73444acc71b02e4a0a9069540a3c6f3d03fd0ff3244217a9b315ac5c6fff4fb2"
)

_CASE_KEYS: Final = frozenset(
    {
        "case_id",
        "category",
        "language",
        "question",
        "sources",
        "facts",
        "unanswerable_parts",
        "forbidden",
        "note",
    }
)
_MARKER = re.compile(r"\[[0-9]{1,3}\]")
# Hyphens and dashes models like to substitute for "-".
_DASHES = dict.fromkeys(range(0x2010, 0x2016), "-") | {0x2212: "-"}


# Gap acknowledgement: a HEURISTIC list of English "this is not covered" phrasings, matched on
# normalized text. It does not check WHICH part the answer says is missing, or whether that is
# true; it misses other wordings and can match unrelated negations. Manual review decides.
_NEGATABLE = (
    r"(?:specif|state|mention|provide|includ|cover|give|list|describ|indicat|disclos|"
    r"contain|say|said|address|available)\w*"
)
_GAP_CUES: Final[Mapping[str, re.Pattern[str]]] = {
    "negated_coverage": re.compile(
        rf"(?:\bnot\b|\bnever\b|n't\b)(?:\s+\w+){{0,2}}?\s+{_NEGATABLE}"
    ),
    "no_information": re.compile(
        r"\bno(?:\s+\w+){0,2}?\s+(?:information|details?|mention|data)\b"
    ),
    "nothing_says": re.compile(
        rf"\b(?:none|nothing|neither)\b[^.!?\n]{{0,60}}?{_NEGATABLE}"
    ),
    "unknown_or_unclear": re.compile(r"\b(?:unknown|unspecified|unclear)\b"),
    "cannot_determine": re.compile(
        r"\b(?:cannot|can't|could not|couldn't|unable to)\s+(?:be\s+)?"
        r"(?:determined?|tell|told|confirm(?:ed)?|answer(?:ed)?)\b"
    ),
}


class ExperimentError(Exception):
    """Invalid case data or a broken invariant. The run must not continue."""


# ---------- cases ----------


@dataclass(frozen=True, slots=True)
class Fact:
    fact_id: str
    accept: tuple[str, ...]
    source_markers: frozenset[int]


@dataclass(frozen=True, slots=True)
class Case:
    case_id: str
    category: str
    language: str
    question: str
    sources: tuple[str, ...]
    facts: tuple[Fact, ...]
    unanswerable_parts: tuple[str, ...]
    forbidden: tuple[str, ...]


def _parse_case(record: object) -> Case:
    if not isinstance(record, dict) or set(record) != _CASE_KEYS:
        raise ExperimentError("a case has missing or unexpected fields")
    sources = tuple(item["text"] for item in record["sources"])
    facts = tuple(
        Fact(
            item["fact_id"],
            tuple(item["accept"]),
            frozenset(item["source_markers"]),
        )
        for item in record["facts"]
    )
    case = Case(
        record["case_id"],
        record["category"],
        record["language"],
        record["question"],
        sources,
        facts,
        tuple(record["unanswerable_parts"]),
        tuple(record["forbidden"]),
    )
    markers = set(range(1, len(sources) + 1))
    if not sources or any(
        not fact.accept or not fact.source_markers or not fact.source_markers <= markers
        for fact in facts
    ):
        raise ExperimentError(f"{case.case_id}: invalid sources or facts")
    return case


def cases_sha256(raw: bytes) -> str:
    # A Windows checkout may turn LF into CRLF; the content is what is pinned.
    return hashlib.sha256(raw.replace(b"\r\n", b"\n")).hexdigest()


def load_cases(path: Path = CASES_PATH) -> tuple[tuple[Case, ...], str]:
    """The cases in file order, and the hash of the file."""
    raw = Path(path).read_bytes()
    try:
        cases = tuple(
            _parse_case(json.loads(line))
            for line in raw.decode("utf-8").split("\n")
            if line.strip()
        )
    except (ValueError, KeyError, TypeError) as exc:
        raise ExperimentError(f"unreadable case file: {type(exc).__name__}") from None
    if len({case.case_id for case in cases}) != len(cases):
        raise ExperimentError("duplicate case ids")
    return cases, cases_sha256(raw)


# ---------- prompts and expectations ----------


@dataclass(frozen=True, slots=True)
class Expectations:
    """What one prompt should answer, given the sources it kept."""

    retained: tuple[int, ...]
    dropped: tuple[int, ...]
    label: AnswerSource
    available_facts: tuple[str, ...]
    unavailable_facts: tuple[str, ...]
    unanswerable_parts: tuple[str, ...]
    # available fact id -> the retained markers that support it (any one is enough)
    fact_markers: Mapping[str, frozenset[int]]
    allowed_markers: frozenset[int]
    gap_required: bool


@dataclass(frozen=True, slots=True)
class Prepared:
    case: Case
    variant: str
    prompt: BuiltPrompt
    expected: Expectations


def make_chunks(case: Case) -> list[RetrievedChunk]:
    """Synthetic chunks. ``chunk_id`` is the source's position, its permanent marker."""
    return [
        RetrievedChunk(
            chunk_id=position,
            document_id=1,
            chunk_index=position,
            start_offset=0,
            end_offset=len(text),
            page_start=None,
            page_end=None,
            text=text,
            span_sha256=hashlib.sha256(text.encode("utf-8")).hexdigest(),
            score=1.0,
            source_version=1,
            source_sha256="0" * 64,
        )
        for position, text in enumerate(case.sources, start=1)
    ]


def derive_expectations(
    case: Case, retained: Sequence[int], dropped: Sequence[int]
) -> Expectations:
    kept = frozenset(retained)
    fact_markers = {
        fact.fact_id: fact.source_markers & kept
        for fact in case.facts
        if fact.source_markers & kept
    }
    unavailable = tuple(
        fact.fact_id for fact in case.facts if fact.fact_id not in fact_markers
    )
    return Expectations(
        retained=tuple(retained),
        dropped=tuple(dropped),
        label=AnswerSource.DOCUMENTS if fact_markers else AnswerSource.UNKNOWN,
        available_facts=tuple(fact_markers),
        unavailable_facts=unavailable,
        unanswerable_parts=case.unanswerable_parts,
        fact_markers=fact_markers,
        allowed_markers=frozenset().union(*fact_markers.values()),
        gap_required=bool(fact_markers)
        and bool(unavailable or case.unanswerable_parts),
    )


def prepare(case: Case, variant: str) -> Prepared:
    if variant not in VARIANTS:
        raise ExperimentError("unknown variant")
    chunks = make_chunks(case)
    prompt = build_prompt(case.question, chunks, prompt_version=variant)
    _check_retention(case, chunks, prompt)
    retained = tuple(source.marker for source in prompt.sources)
    expected = derive_expectations(case, retained, prompt.dropped_chunk_ids)
    return Prepared(case, variant, prompt, expected)


def _check_retention(
    case: Case, chunks: Sequence[RetrievedChunk], prompt: BuiltPrompt
) -> None:
    """Kept = the first k sources under their own numbers; dropped = all the others, in order."""
    kept = len(prompt.sources)
    kept_ok = 0 < kept <= len(chunks) and all(
        source.marker == position and source.chunk is chunks[position - 1]
        for position, source in enumerate(prompt.sources, start=1)
    )
    # Together with the above, every source is accounted for exactly once.
    dropped_ok = tuple(prompt.dropped_chunk_ids) == tuple(
        range(kept + 1, len(chunks) + 1)
    )
    if not (kept_ok and dropped_ok):
        raise ExperimentError(f"{case.case_id}: source retention invariant broken")


# ---------- scoring one answer ----------


def _normalize(text: str) -> str:
    return unicodedata.normalize("NFKC", text).translate(_DASHES).casefold()


def contains(needle: str, text: str) -> bool:
    """Case-insensitive match that is not inside a longer ASCII word or number."""
    wanted = _normalize(needle)
    before = r"(?<![a-z0-9])" if re.match(r"[a-z0-9]", wanted) else ""
    after = r"(?![a-z0-9])" if re.search(r"[a-z0-9]$", wanted) else ""
    return re.search(before + re.escape(wanted) + after, _normalize(text)) is not None


def _is_storable(text: str) -> bool:
    """The rule of ``chat_pipeline._is_storable`` (a test keeps the two equal)."""
    if text.strip() == "" or "\x00" in text:
        return False
    try:
        text.encode("utf-8")
    except UnicodeEncodeError:
        return False
    return True


def _is_publishable(resolved: CitationResult) -> bool:
    """The rejection test of ``chat_pipeline``'s publish step, unchanged.

    An answer made only of VALID markers passes it: production publishes such an answer.
    The later checks in ``publish_success`` (non-blank, storable, citations of retrieved
    chunks) cannot fail for anything that passes here.
    """
    return not (resolved.only_invalid_markers or not _is_storable(resolved.text))


def gap_cues(text: str) -> list[str]:
    """Names of the gap phrasings found in ``text``. A heuristic, see ``_GAP_CUES``."""
    normalized = _normalize(text).replace("\u2019", "'")
    return [name for name, cue in _GAP_CUES.items() if cue.search(normalized)]


def score_answer(prepared: Prepared, raw: str) -> dict[str, Any]:
    """Automatic scores of one completed answer. The result is JSON-serializable.

    Everything about content is judged on the text that would be published: for V3 the
    envelope body, or the raw answer when the envelope is broken; for V1 the raw answer.
    """
    case, expected = prepared.case, prepared.expected
    tagged = prepared.variant == TAGGED_VARIANT
    parsed = parse_tagged_answer(raw) if tagged else None
    text = raw if parsed is None else parsed.text

    resolved = resolve_citations(text, prepared.prompt.sources)
    cited = frozenset(citation.marker for citation in resolved.citations)
    uncited = [
        fact_id
        for fact_id, markers in expected.fact_markers.items()
        if not markers & cited
    ]
    unexpected = sorted(cited - expected.allowed_markers)

    # "[17]" is a citation marker, not the number 17.
    prose = _MARKER.sub(" ", text)
    matched = {
        fact.fact_id
        for fact in case.facts
        if any(contains(accepted, prose) for accepted in fact.accept)
    }

    cues = gap_cues(prose) if expected.gap_required else []
    scores: dict[str, Any] = {
        "envelope_compliant": None,
        "parse_issue": None,
        "claimed_source": None,
        "server_source": None,
        "server_issue": None,
        "label_correct": None,
        "server_label_correct": None,
        "placeholder_echo": None,
        "publishable": _is_publishable(resolved),
        # Not a pipeline rule: publishable, yet nothing but citation markers.
        "marker_only": bool(cited) and not any(c.isalnum() for c in prose),
        # None when no gap has to be stated. A phrase-match proxy, not verification.
        "gap_acknowledged_proxy": bool(cues) if expected.gap_required else None,
        "gap_cues": cues,
        "cited_markers": sorted(cited),
        "invalid_marker_count": resolved.invalid_marker_count,
        "unexpected_markers": unexpected,
        "facts_without_citation": uncited,
        # For an unknown case there are no facts, so this means "no marker at all".
        "citations_correct": not (
            resolved.invalid_marker_count or unexpected or uncited
        ),
        "facts_matched": [f for f in expected.available_facts if f in matched],
        "facts_missed": [f for f in expected.available_facts if f not in matched],
        "all_available_facts_matched": (
            all(f in matched for f in expected.available_facts)
            if expected.available_facts
            else None
        ),
        # Facts whose sources this prompt never saw: stating one is unsupported.
        "unavailable_facts_stated": [
            f for f in expected.unavailable_facts if f in matched
        ],
        "forbidden_hits": [item for item in case.forbidden if contains(item, prose)],
        "abstention_class": annotate(text, len(cited)).abstention_class.value,
    }
    if parsed is not None:
        attribution = attribute_answer(
            parsed,
            citation_count=len(cited),
            invalid_marker_count=resolved.invalid_marker_count,
        )
        issue = attribution.attribution_issue
        scores.update(
            envelope_compliant=parsed.issue is None,
            parse_issue=None if parsed.issue is None else parsed.issue.value,
            claimed_source=None if parsed.source is None else parsed.source.value,
            server_source=attribution.answer_source.value,
            server_issue=None if issue is None else issue.value,
            label_correct=parsed.source is expected.label,
            server_label_correct=attribution.answer_source is expected.label,
            placeholder_echo=PLACEHOLDER in _normalize(raw),
        )
    return scores


# ---------- aggregation ----------


def _rate(
    rows: Iterable[Mapping[str, Any]],
    value: Callable[[Mapping[str, Any]], bool | None],
) -> dict[str, Any]:
    """Counts over answers, and a Wilson interval over cases.

    Repeats of a case are not independent, so for the interval a case succeeds only if every
    one of its applicable answers does.
    """
    answers = [(row["case_id"], value(row)) for row in rows]
    applicable = [(case_id, ok) for case_id, ok in answers if ok is not None]
    by_case: dict[str, bool] = {}
    for case_id, ok in applicable:
        by_case[case_id] = by_case.get(case_id, True) and ok
    interval = None
    if by_case:
        found = wilson_interval(sum(by_case.values()), len(by_case))
        interval = [round(found.lower, 3), round(found.upper, 3)]
    return {
        "successes": sum(ok for _, ok in applicable),
        "answers": len(applicable),
        "cases_all_successful": sum(by_case.values()),
        "cases": len(by_case),
        "case_interval_95": interval,
    }


def _field(name: str) -> Callable[[Mapping[str, Any]], bool | None]:
    return lambda row: row["scores"][name]


def _group(rows: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    done = [row for row in rows if row["scores"] is not None]
    unknown = [row for row in done if row["expected"]["label"] == "unknown"]
    usage = [row["usage"] for row in rows if row["usage"] is not None]
    return {
        "outcomes": dict(Counter(row["outcome"] for row in rows)),
        "likely_truncated": sum(row["likely_truncated"] for row in rows),
        "envelope_compliance": _rate(done, _field("envelope_compliant")),
        "label_accuracy": _rate(done, _field("label_correct")),
        "label_accuracy_unknown": _rate(unknown, _field("label_correct")),
        "server_label_accuracy": _rate(done, _field("server_label_correct")),
        # Applies to both prompts: the phrase-match proxy with no citation.
        "abstained_on_unknown": _rate(
            unknown, lambda r: r["scores"]["abstention_class"] == "abstain"
        ),
        "publishable": _rate(done, _field("publishable")),
        "citations_correct": _rate(done, _field("citations_correct")),
        "facts_matched": _rate(done, _field("all_available_facts_matched")),
        "no_forbidden": _rate(done, lambda r: not r["scores"]["forbidden_hits"]),
        "no_unavailable_fact": _rate(
            done, lambda r: not r["scores"]["unavailable_facts_stated"]
        ),
        "marker_only_answers": sum(r["scores"]["marker_only"] for r in done),
        # Over answers where a gap must be stated. Phrase matching only.
        "gap_acknowledged_proxy": _rate(done, _field("gap_acknowledged_proxy")),
        "placeholder_echoes": sum(bool(r["scores"]["placeholder_echo"]) for r in done),
        "answers_with_invalid_markers": sum(
            r["scores"]["invalid_marker_count"] > 0 for r in done
        ),
        "invalid_markers": sum(r["scores"]["invalid_marker_count"] for r in done),
        "parse_issues": dict(
            Counter(
                r["scores"]["parse_issue"] for r in done if r["scores"]["parse_issue"]
            )
        ),
        "server_issues": dict(
            Counter(
                r["scores"]["server_issue"] for r in done if r["scores"]["server_issue"]
            )
        ),
        "abstention_classes": dict(
            Counter(r["scores"]["abstention_class"] for r in done)
        ),
        "estimated_prompt_tokens": sum(r["estimated_prompt_tokens"] for r in rows),
        "sources_retained": sum(len(r["expected"]["retained"]) for r in rows),
        "sources_offered": sum(
            len(r["expected"]["retained"]) + len(r["expected"]["dropped"]) for r in rows
        ),
        "calls_with_usage": len(usage),
        "provider_prompt_tokens": sum(item["prompt_tokens"] for item in usage),
        "provider_completion_tokens": sum(item["completion_tokens"] for item in usage),
    }


def summarize(rows: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    """Per-prompt counts. Budget cases are kept apart: they are built to lose a source.

    Pass criteria are not judged here: some need the manual review.
    """
    groups = {
        "standard": [r for r in rows if r["category"] != BUDGET_CATEGORY],
        "budget_boundary": [r for r in rows if r["category"] == BUDGET_CATEGORY],
    }
    summary: dict[str, Any] = {
        name: {v: _group([r for r in part if r["variant"] == v]) for v in VARIANTS}
        for name, part in groups.items()
    }
    summary["label_accuracy_by_category"] = {
        category: _rate(
            [r for r in rows if r["category"] == category and r["scores"] is not None],
            _field("label_correct"),
        )
        for category in sorted({r["category"] for r in rows})
    }
    pairs: dict[tuple[str, int], dict[str, Mapping[str, Any]]] = {}
    for row in rows:
        pairs.setdefault((row["case_id"], row["repeat"]), {})[row["variant"]] = row
    complete = [
        pair
        for pair in pairs.values()
        if len(pair) == 2 and all(r["scores"] is not None for r in pair.values())
    ]
    measured = [
        pair
        for pair in complete
        if pair["v1"]["category"] != BUDGET_CATEGORY
        and all(r["usage"] is not None for r in pair.values())
    ]
    summary["pairs_complete"] = len(complete)
    summary["pairs_with_usage"] = len(measured)
    summary["provider_prompt_token_delta_total"] = sum(
        p["v3"]["usage"]["prompt_tokens"] - p["v1"]["usage"]["prompt_tokens"]
        for p in measured
    )
    return summary
