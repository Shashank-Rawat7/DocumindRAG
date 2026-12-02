"""C11.3: the offline metrics of the V1 RAG baseline (dev split), computed from C11.2 ``QuestionRecord``s.

Pure functions: no database, no file I/O, no network, no model. The inputs are the question records, the dev
gold ``Question`` objects (from ``runner_inputs.DevInputs``; the withheld split is never involved) and the recorded
bootstrap seed. The outputs are C11.1 ``MetricEntry`` / ``DescriptiveEntry`` values plus auxiliary counts that the
report schema has no field for.

Reused unchanged from E2: ``hit_at_k``, ``unit_recall_at_k``, ``evidence_coverage_at_k``, ``is_relevant`` (the
half-coverage relevance rule, the default), ``aggregate`` (which uses ``wilson_interval`` and
``bootstrap_mean_interval``), and ``wilson_interval`` / ``bootstrap_mean_interval`` directly where ``aggregate``
does not fit (unanswerable questions have no retrieval type; citation metrics are not retrieval series).

Sections. Answerable (A) and unanswerable (U) are never pooled in any metric, count or slice summary. The one
exception is forced by the C11.1 schema: ``DescriptiveEntry`` has no section field, so the report-level
descriptives cover all questions; the per-section descriptives are returned separately.

Definitions (v4, after the C11.3 review). "Published" is outcome category O1. Every ratio is per section.

Expected, recorded and missing questions. ``compute_metrics`` takes the run's expected question ids
(``RagRunIdentity.question_ids``). Each section reports expected, recorded and missing counts. A missing question has
no ``QuestionRecord``: none is invented and it is given no outcome category, no capture status and no score. Rates
whose population is "published answers" (zero-citation, abstention, validity, invalid-marker incidence), precision,
outcomes, slices and the operational descriptives describe the RECORDED questions only. Two quantities use the
expected population instead: the citation-evidence-alignment denominator and the unverified bounds. The status
``MISSING_QUESTIONS`` (C11.1) keeps such a run INCOMPLETE.

  context_hit / context_unit_recall / context_coverage (A)
      population: answerable questions whose captured context is VERIFIED or NO_CONTEXT_SUPPLIED. A question
      with no context supplied scores 0 on all three (its ranking is empty); failed and uncertain generations stay
      in with their supplied context. Questions with UNVERIFIED context (mismatch, ambiguous, lost) are excluded
      from these denominators and reported separately in ``unverified_bounds``: lower = every unverified AND every
      missing question scored 0, upper = every one scored 1, both over all expected answerable questions. The
      unverified and the missing questions are counted separately and neither is treated as verified. Values are the E2
      metrics over the captured sources, ``TOP_K`` = 4, half-coverage relevance. Hit: Wilson. Recall, coverage:
      bootstrap (``numerator`` counts questions whose value is exactly 1). One observation cannot be bootstrapped
      and C11.1 cannot hold a value without its interval, so that metric is listed in ``unavailable`` with its
      observed value instead of a ``MetricEntry``.
  citation_validity (A and U, no interval)
      persisted citations of published answers whose context is VERIFIED ("eligible"); valid = the persisted
      citation equals its captured source (exact identity). Citations of unverified context are unscorable
      (counted, not invalid). A citation that fails the match stays in the denominator and, through C11.1's
      ``citation_violations``, makes the run INCOMPLETE (never the official baseline).
  invalid_marker_incidence (A and U; auxiliary, Wilson)
      published questions with at least one invalid marker / published questions with VERIFIED context.
      The total number of invalid-marker occurrences is reported separately (all published, and verified only).
      Markers are matched syntactically and stay in the published answer: neither figure measures grounding
      or hallucination.
  citation_evidence_alignment (A, Wilson)
      denominator: ALL EXPECTED answerable questions (26), recorded or not. Success: a published answer with at least one persisted citation row
      relevant to a gold span. Unpublished (failed, uncertain), uncited, non-aligned and missing questions score 0.
      Unverified context stays in: relevance is judged on the persisted citation rows (corpus resolved from the
      document id through verified captures; an unresolvable document is counted and scores not relevant).
  citation_precision (A, bootstrap, macro)
      per published answerable question with at least one persisted citation (any capture status): relevant
      persisted rows / persisted rows; the metric is the mean over those questions, never a pooled ratio. The
      pooled aligned and total citation counts are reported descriptively (``SectionCounts``).
  zero_citation_rate (A and U, Wilson)
      published answers with zero citations / published answers. Independent of validity.
  phrase_match_abstention_proxy (A and U, Wilson)
      published answers annotated ABSTAIN / published answers. MIXED and NONE are separate counts and are not in
      the numerator. A heuristic phrase-match proxy, not a correctness metric; this module reads the annotation
      already on each record and contains no matching logic.
  outcomes (A and U)
      O1-O5 counts over the RECORDED questions of the section, the O2 count split by error code, and the missing
      (unrecorded) questions as a separate count with no category.

Operational descriptives (no thresholds; ``n, mean, min, median, nearest-rank p90, max``):
  generation latency: only provider calls that returned a result (every kind but RAISED); COMPLETED calls are
  also reported alone and every result kind separately. Pipeline latency: every question. Retry sleep: every
  question, reported separately. Observed token usage: provider calls that reported usage (prompt, completion and
  their per-call sum ``prompt + completion``, with the aggregate of that sum). Ledger charges: every
  attempt, split by basis (``usage``: charged the reported usage; ``reservation``: charged the reservation;
  ``zero_charge``: charged nothing). Citation behaviour: citation-count distribution, mean (over published
  answers) and maximum, and the share of cited answers whose citations all come from one document.

Slices. Retrieval-type slices of the three answerable context metrics come from ``aggregate``; a slice with fewer
than ``MIN_SLICE_QUESTIONS`` (10) questions reports its count only. Unanswerable questions are counted by
``unanswerable_type`` and are always counts only (there are 10 of them in total).
"""
from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field

from app.rag.evaluation import statistics as stats
from app.rag.evaluation.aggregation import (
    BINARY,
    CONTINUOUS,
    MIN_SLICE_QUESTIONS,
    STATUS_OK,
    QuestionObservation,
    SeriesSpec,
    aggregate,
)
from app.rag.evaluation.metrics import (
    DEFAULT_RULE,
    RankedChunk,
    evidence_coverage_at_k,
    hit_at_k,
    is_relevant,
    unit_recall_at_k,
)
from app.rag.evaluation.rag_report import (
    TOP_K,
    AbstentionClass,
    CaptureStatus,
    CitationRecord,
    DescriptiveEntry,
    DescriptiveName,
    IntervalMethod,
    MetricEntry,
    MetricName,
    OutcomeCategory,
    QuestionRecord,
    ResultKind,
    Section,
)
from app.rag.evaluation.schema import Question, Span
from app.rag.evaluation.structure import derive_structure

CONTEXT_SERIES = (SeriesSpec("context_hit", BINARY), SeriesSpec("context_unit_recall", CONTINUOUS),
                  SeriesSpec("context_coverage", CONTINUOUS))
_ZERO = (None, None, None, IntervalMethod.NONE)
INVALID_MARKER_INCIDENCE = "invalid_marker_incidence"
ONE_OBSERVATION = "ONE_OBSERVATION_NO_BOOTSTRAP"
_NO_CONTEXT = (CaptureStatus.VERIFIED, CaptureStatus.NO_CONTEXT_SUPPLIED)
_LEDGER_BASES = ("usage", "reservation", "zero_charge")


class MetricsError(Exception):
    """The records and the gold questions cannot be scored. Fixed codes; never any question or answer text."""

    def __init__(self, code: str) -> None:
        super().__init__(code)
        self.code = code


@dataclass(frozen=True, slots=True)
class Distribution:
    """Plain descriptive statistics; ``p90`` is the nearest-rank 90th percentile. No thresholds anywhere."""

    n: int
    mean: float | None
    minimum: float | None
    median: float | None
    p90: float | None
    maximum: float | None


@dataclass(frozen=True, slots=True)
class ExtraMetric:
    """A question-level metric the C11.1 ``MetricName`` enum has no member for (reported next to the report)."""

    name: str
    section: Section
    numerator: int
    denominator: int
    value: float | None
    ci_low: float | None
    ci_high: float | None
    interval_method: IntervalMethod


@dataclass(frozen=True, slots=True)
class UnverifiedBounds:
    """Best and worst case for the answerable questions that are not in the metric: unverified and missing.

    ``lower`` scores every unverified and every missing question 0 and ``upper`` scores every one 1; both are taken
    over all ``scored + unverified + missing`` (= expected) answerable questions. Unverified and missing questions
    are counted separately. They are not confidence intervals.
    """

    name: str
    scored: int
    unverified: int
    missing: int  # expected answerable questions with no record at all (neither verified nor unverified)
    lower: float | None
    upper: float | None


@dataclass(frozen=True, slots=True)
class UnavailableMetric:
    """A metric C11.1 cannot represent: one observation has no bootstrap interval, and a value needs its interval."""

    name: MetricName
    section: Section
    n: int
    observed: tuple[tuple[str, float], ...]
    counts: tuple[tuple[str, int], ...]
    reason: str


@dataclass(frozen=True, slots=True)
class LedgerBasis:
    attempts: int
    total_tokens: int
    distribution: Distribution


@dataclass(frozen=True, slots=True)
class Timing:
    generate_result_ms: Distribution  # every provider call that returned a result (all kinds but RAISED)
    generate_completed_ms: Distribution  # the completed calls alone
    generate_by_kind_ms: dict[str, Distribution]  # one distribution per result kind that occurred (not RAISED)
    raised_calls: int  # calls that raised: no result, so no generation latency
    pipeline_wall_ms: Distribution  # every question
    retry_sleep_ms: Distribution  # every question (zero when the question never slept)
    questions_with_retry_sleep: int


@dataclass(frozen=True, slots=True)
class Tokens:
    observed_prompt: Distribution  # provider calls that reported usage
    observed_completion: Distribution
    observed_total: Distribution  # per call with usage: prompt_tokens + completion_tokens
    observed_prompt_total: int
    observed_completion_total: int
    observed_total_tokens: int  # the sum over those calls of prompt + completion; never mixed with ledger charges
    ledger: dict[str, LedgerBasis]  # usage / reservation / zero_charge; every attempt appears in exactly one
    ledger_total: int


@dataclass(frozen=True, slots=True)
class Operational:
    section: Section
    timing: Timing
    tokens: Tokens


@dataclass(frozen=True, slots=True)
class CitationBehaviour:
    section: Section
    published: int
    count_distribution: tuple[tuple[int, int], ...]  # (citations in an answer, published answers), ascending
    mean_citations: float | None  # over published answers (zero-citation answers included)
    max_citations: int | None
    cited: int
    single_document: int  # cited answers whose citations all come from one document
    single_document_share: float | None  # single_document / cited


@dataclass(frozen=True, slots=True)
class SectionCounts:
    """Counts the report schema has no field for, per section."""

    section: Section
    expected: int  # questions the run was to record in this section
    recorded: int  # questions that have a record
    missing: int  # expected - recorded: no record, no outcome category (never invented)
    missing_ids: tuple[str, ...]
    published: int
    not_published: int  # recorded questions that are not O1
    outcome_categories: dict[str, int]  # O1..O5 over the RECORDED questions of the section
    o2_error_codes: dict[str, int]  # the O2 count split by error code
    context_eligible: int  # answerable only: questions in the context denominators (verified + no context)
    context_scored_zero: int  # of those, questions with no context supplied (scored 0)
    context_excluded: dict[str, int]  # unverified capture status -> questions excluded from the context metrics
    citations_persisted: int
    citations_eligible: int  # persisted citations of published answers with verified context
    citations_valid: int
    citations_invalid: int  # eligible but not matching: each one blocks a complete report (citation_violation)
    citations_unscorable: int  # citations of published answers whose context is not verified
    cited_questions_unscorable: int  # published, cited answers with unverified context (validity unscorable)
    citations_unresolved: int  # persisted citations whose document has no corpus key (answerable; not relevant)
    citations_aligned_pooled: int  # descriptive only: relevant persisted citations of the precision questions
    citations_pooled_total: int  # descriptive only: persisted citations of the precision questions
    invalid_markers_removed: int  # historical name: occurrences in all published answers (none is removed)
    invalid_markers_verified: int  # occurrences in published answers with verified context
    abstain: int
    mixed: int
    none: int


@dataclass(frozen=True, slots=True)
class SliceSummary:
    """One slice of one section. ``values`` is present only for a slice of at least 10 questions."""

    section: Section
    slice_kind: str  # "retrieval_type" | "unanswerable_type"
    slice_name: str
    n: int
    estimated: bool
    values: tuple[tuple[str, float], ...] | None


@dataclass(frozen=True, slots=True)
class MetricsResult:
    metrics: tuple[MetricEntry, ...]
    descriptives: tuple[DescriptiveEntry, ...]  # all questions: the schema has no section field here
    descriptives_by_section: dict[Section, tuple[DescriptiveEntry, ...]]
    counts: dict[Section, SectionCounts]
    slices: tuple[SliceSummary, ...] = field(default_factory=tuple)
    extra_metrics: tuple[ExtraMetric, ...] = field(default_factory=tuple)
    unverified_bounds: tuple[UnverifiedBounds, ...] = field(default_factory=tuple)
    unavailable: tuple[UnavailableMetric, ...] = field(default_factory=tuple)
    operational: dict[Section, Operational] = field(default_factory=dict)
    citation_behaviour: dict[Section, CitationBehaviour] = field(default_factory=dict)


# ---------- helpers ----------

def _published(record: QuestionRecord) -> bool:
    return record.outcome_category is OutcomeCategory.O1_PUBLISHED


def _verified(record: QuestionRecord) -> bool:
    return record.capture.status is CaptureStatus.VERIFIED


def _ranking(record: QuestionRecord) -> list[RankedChunk]:
    return [RankedChunk(s.corpus_key, s.start_offset, s.end_offset, s.chunk_text_sha256)
            for s in record.capture.sources[:TOP_K]]


def _spans(question: Question) -> list[Span]:
    return [span for unit in question.units for span in unit.spans]


def _extra(name: str, section: Section, successes: int, n: int) -> ExtraMetric:
    if n == 0:
        return ExtraMetric(name, section, 0, 0, None, None, None, IntervalMethod.NONE)
    w = stats.wilson_interval(successes, n)
    return ExtraMetric(name, section, successes, n, w.rate, w.lower, w.upper, IntervalMethod.WILSON)


def _binary_entry(name: MetricName, section: Section, successes: int, n: int, **counts: int | None) -> MetricEntry:
    extra = {"n_contributing": None, "n_published_without_citation": None, "n_not_published": None, **counts}
    if n == 0:
        return MetricEntry(name, section, 0, 0, None, None, None, IntervalMethod.NONE, **extra)
    w = stats.wilson_interval(successes, n)
    return MetricEntry(name, section, successes, n, w.rate, w.lower, w.upper, IntervalMethod.WILSON, **extra)


def _continuous(name: MetricName, section: Section, observations: list[tuple[str, float]], seed: int,
                resamples: int, **counts: int) -> tuple[MetricEntry | None, UnavailableMetric | None]:
    """A bootstrap-mean entry; with exactly one observation no entry exists (see ``UnavailableMetric``)."""
    n = len(observations)
    extra: dict[str, int | None] = {"n_contributing": None, "n_published_without_citation": None,
                                    "n_not_published": None, **counts}
    if n == 0:
        return MetricEntry(name, section, 0, 0, None, None, None, IntervalMethod.NONE, **extra), None
    if n == 1:
        return None, UnavailableMetric(name, section, 1, tuple(observations), tuple(sorted(counts.items())),
                                       ONE_OBSERVATION)
    b = stats.bootstrap_mean_interval(observations, seed, resamples)
    full = sum(1 for _, value in observations if value == 1.0)
    return MetricEntry(name, section, full, n, b.mean, b.lower, b.upper, IntervalMethod.BOOTSTRAP, **extra), None


def _distribution(values: Sequence[float]) -> Distribution:
    if not values:
        return Distribution(0, None, None, None, None, None)
    ordered = sorted(values)
    n, mid = len(ordered), len(ordered) // 2
    median = float(ordered[mid]) if n % 2 else (ordered[mid - 1] + ordered[mid]) / 2
    p90 = float(ordered[(9 * n + 9) // 10 - 1])  # nearest rank: the ceil(0.9 n)-th smallest
    return Distribution(n, math.fsum(ordered) / n, float(ordered[0]), float(median), p90, float(ordered[-1]))


def _describe(name: DescriptiveName, values: Sequence[float]) -> DescriptiveEntry:
    d = _distribution(values)
    return DescriptiveEntry(name, d.n, d.mean, d.median, d.minimum, d.maximum)


def _result_calls(records: Sequence[QuestionRecord]) -> list:
    return [c for q in records for c in q.provider_calls if c.result_kind is not ResultKind.RAISED]


def _descriptives(records: Sequence[QuestionRecord]) -> tuple[DescriptiveEntry, ...]:
    calls = [c for q in records for c in q.provider_calls]
    attempts = [a for q in records for a in q.attempts]
    return (
        _describe(DescriptiveName.GENERATE_MS, [c.generate_ms for c in _result_calls(records)]),
        _describe(DescriptiveName.PIPELINE_WALL_MS, [q.pipeline_wall_ms for q in records]),
        _describe(DescriptiveName.PROMPT_TOKENS, [c.prompt_tokens for c in calls if c.prompt_tokens is not None]),
        _describe(DescriptiveName.COMPLETION_TOKENS,
                  [c.completion_tokens for c in calls if c.completion_tokens is not None]),
        _describe(DescriptiveName.CHARGED_TOKENS, [a.charged_tokens for a in attempts]),
    )


def _operational(section: Section, records: Sequence[QuestionRecord]) -> Operational:
    calls = [c for q in records for c in q.provider_calls]
    result_calls = _result_calls(records)
    by_kind = {kind.value: _distribution([c.generate_ms for c in result_calls if c.result_kind is kind])
               for kind in ResultKind if kind is not ResultKind.RAISED
               and any(c.result_kind is kind for c in result_calls)}
    timing = Timing(
        _distribution([c.generate_ms for c in result_calls]),
        _distribution([c.generate_ms for c in result_calls if c.result_kind is ResultKind.COMPLETED]),
        by_kind, sum(1 for c in calls if c.result_kind is ResultKind.RAISED),
        _distribution([q.pipeline_wall_ms for q in records]),
        _distribution([q.retry_sleep_ms for q in records]), sum(1 for q in records if q.retry_sleep_ms > 0))
    usage = [c for c in calls if c.prompt_tokens is not None]
    basis: dict[str, list[int]] = {b: [] for b in _LEDGER_BASES}
    for attempt in (a for q in records for a in q.attempts):
        if attempt.charged_tokens == 0:
            basis["zero_charge"].append(0)
        elif attempt.prompt_tokens is not None:
            basis["usage"].append(attempt.charged_tokens)
        else:
            basis["reservation"].append(attempt.charged_tokens)
    ledger = {b: LedgerBasis(len(v), sum(v), _distribution(v)) for b, v in basis.items()}
    per_call_total = [c.prompt_tokens + c.completion_tokens for c in usage]
    tokens = Tokens(
        _distribution([c.prompt_tokens for c in usage]), _distribution([c.completion_tokens for c in usage]),
        _distribution(per_call_total), sum(c.prompt_tokens for c in usage), sum(c.completion_tokens for c in usage),
        sum(per_call_total), ledger, sum(x.total_tokens for x in ledger.values()))
    return Operational(section, timing, tokens)


def _check_inputs(records: Sequence[QuestionRecord], gold: Mapping[str, Question]) -> None:
    seen: set[str] = set()
    for record in records:
        if record.question_id in seen:
            raise MetricsError("DUPLICATE_QUESTION")
        seen.add(record.question_id)
        question = gold.get(record.question_id)
        if question is None:
            raise MetricsError("GOLD_MISSING")
        if question.split != "dev":
            raise MetricsError("NOT_DEV_SPLIT")  # the held-out split is never scored here
        if question.answerable is not (record.section is Section.ANSWERABLE):
            raise MetricsError("SECTION_MISMATCH")


def _corpus_by_document(records: Sequence[QuestionRecord]) -> dict[int, str]:
    """document id -> corpus key, from verified captures only; a conflict means the evidence is inconsistent."""
    mapping: dict[int, str] = {}
    for record in records:
        if not _verified(record):
            continue
        for source in record.capture.sources:
            if mapping.setdefault(source.document_id, source.corpus_key) != source.corpus_key:
                raise MetricsError("DOCUMENT_CORPUS_CONFLICT")
    return mapping


# ---------- the context metrics (answerable) ----------

def _context_metrics(answerable: list[QuestionRecord], gold: Mapping[str, Question], seed: int, resamples: int,
                     missing: int) -> tuple[list[MetricEntry], list[UnavailableMetric], list[UnverifiedBounds], dict[str, int],
                                int, list[SliceSummary]]:
    excluded: dict[str, int] = {}
    observations: list[QuestionObservation] = []
    scored_zero = 0
    for record in answerable:
        if record.capture.status not in _NO_CONTEXT:
            key = record.capture.status.value
            excluded[key] = excluded.get(key, 0) + 1
            continue
        question, ranking = gold[record.question_id], _ranking(record)  # no context supplied: empty ranking, all 0
        scored_zero += record.capture.status is CaptureStatus.NO_CONTEXT_SUPPLIED
        values = (("context_hit", hit_at_k(question, ranking, TOP_K)),
                  ("context_unit_recall", unit_recall_at_k(question, ranking, TOP_K)),
                  ("context_coverage", evidence_coverage_at_k(question, ranking, TOP_K)))
        observations.append(QuestionObservation(record.question_id, derive_structure(question).retrieval_type,
                                                values, ()))
    report = aggregate(observations, CONTEXT_SERIES, seed, resamples, cutoffs=(TOP_K,))
    by_name = {s.name: s for s in report.overall.series}
    section = Section.ANSWERABLE
    unverified = sum(excluded.values())
    hit = by_name["context_hit"]
    entries = [_binary_entry(MetricName.CONTEXT_HIT, section, hit.successes or 0, hit.n)]
    unavailable: list[UnavailableMetric] = []
    totals = {"context_hit": float(hit.successes or 0)}
    for name, series in ((MetricName.CONTEXT_UNIT_RECALL, "context_unit_recall"),
                         (MetricName.CONTEXT_COVERAGE, "context_coverage")):
        result = by_name[series]
        totals[series] = math.fsum(value for _, value in result.outcomes)
        if result.n >= 2 and (result.status != STATUS_OK or result.interval is None):
            raise MetricsError("BOOTSTRAP_UNEXPECTED_STATUS")
        if result.n == 0:
            entries.append(MetricEntry(name, section, 0, 0, *_ZERO, None, None, None))
        elif result.n == 1:
            unavailable.append(UnavailableMetric(name, section, 1, tuple((q, float(v)) for q, v in result.outcomes),
                                                 (), ONE_OBSERVATION))
        else:
            interval = result.interval
            full = sum(1 for _, value in result.outcomes if value == 1.0)
            entries.append(MetricEntry(name, section, full, result.n, interval.mean, interval.lower, interval.upper,
                                       IntervalMethod.BOOTSTRAP, None, None, None))
    total = hit.n + unverified + missing  # the full expected answerable population
    bounds = [UnverifiedBounds(name, hit.n, unverified, missing, (v / total) if total else None,
                               ((v + unverified + missing) / total) if total else None)
              for name, v in totals.items()]
    slices = []
    for part in report.slices:
        estimated = part.series[0].status == STATUS_OK
        values = None
        if estimated:  # only a slice of at least 10 questions carries estimates
            values = tuple((s.name, float(s.rate_or_mean)) for s in part.series if s.rate_or_mean is not None)
        slices.append(SliceSummary(section, "retrieval_type", part.retrieval_type or "", part.n, estimated, values))
    return entries, unavailable, bounds, excluded, scored_zero, slices


# ---------- the citation and answer-behaviour metrics ----------

@dataclass
class _Tally:
    published: int = 0
    zero_citation: int = 0
    abstain: int = 0
    mixed: int = 0
    none: int = 0
    citations: int = 0
    eligible: int = 0
    valid: int = 0
    unscorable: int = 0
    invalid_markers: int = 0
    invalid_markers_verified: int = 0
    verified_published: int = 0
    verified_with_invalid_marker: int = 0
    cited_unscorable: int = 0
    unresolved: int = 0
    aligned: int = 0
    aligned_rows: int = 0
    precision_rows: int = 0
    precision: list[tuple[str, float]] = field(default_factory=list)
    count_distribution: dict[int, int] = field(default_factory=dict)
    cited: int = 0
    single_document: int = 0
    max_citations: int = 0


def _row_relevant(row: CitationRecord, corpus: Mapping[int, str], spans: Sequence[Span]) -> bool | None:
    """Is the persisted citation row relevant to a gold span? ``None`` when its document has no corpus key."""
    key = corpus.get(row.document_id)
    if key is None:
        return None
    chunk = RankedChunk(key, row.start_offset, row.end_offset, row.span_sha256)
    return any(is_relevant(chunk, span, DEFAULT_RULE) for span in spans)


def _tally(records: Sequence[QuestionRecord], gold: Mapping[str, Question], corpus: Mapping[int, str]) -> _Tally:
    t = _Tally()
    for record in records:
        if not _published(record):
            continue
        t.published += 1
        t.invalid_markers += record.invalid_marker_count
        cited = len(record.citations)
        t.citations += cited
        t.count_distribution[cited] = t.count_distribution.get(cited, 0) + 1
        t.max_citations = max(t.max_citations, cited)
        if _verified(record):
            t.verified_published += 1
            t.invalid_markers_verified += record.invalid_marker_count
            t.verified_with_invalid_marker += record.invalid_marker_count > 0
        if cited == 0:
            t.zero_citation += 1
        if record.abstention_class is AbstentionClass.ABSTAIN:
            t.abstain += 1
        elif record.abstention_class is AbstentionClass.MIXED:
            t.mixed += 1
        elif record.abstention_class is AbstentionClass.NONE:
            t.none += 1
        if cited == 0:
            continue
        t.cited += 1
        t.single_document += len({c.document_id for c in record.citations}) == 1
        if _verified(record):
            sources = {s.marker: s for s in record.capture.sources}
            t.eligible += cited
            t.valid += sum(1 for c in record.citations if (s := sources.get(c.marker)) is not None and c.matches(s))
        else:  # validity cannot be judged without verified context: unscorable, never incorrect
            t.unscorable += cited
            t.cited_unscorable += 1
        if record.section is Section.ANSWERABLE:  # alignment and precision use the persisted rows, any context
            spans = _spans(gold[record.question_id])
            flags = [_row_relevant(c, corpus, spans) for c in record.citations]
            relevant = sum(1 for f in flags if f)
            t.unresolved += sum(1 for f in flags if f is None)
            t.aligned += relevant > 0
            t.aligned_rows += relevant
            t.precision_rows += cited
            t.precision.append((record.question_id, relevant / cited))
    return t


def _section_metrics(section: Section, records: list[QuestionRecord], gold: Mapping[str, Question],
                     corpus: Mapping[int, str], seed: int, resamples: int, expected: int,
                     ) -> tuple[list[MetricEntry], list[UnavailableMetric], _Tally]:
    t = _tally(records, gold, corpus)
    entries = [
        MetricEntry(MetricName.CITATION_VALIDITY, section, t.valid, t.eligible,
                    (t.valid / t.eligible) if t.eligible else None, None, None, IntervalMethod.NONE,
                    None, None, None),
        _binary_entry(MetricName.ZERO_CITATION_RATE, section, t.zero_citation, t.published),
        _binary_entry(MetricName.PHRASE_MATCH_ABSTENTION_PROXY, section, t.abstain, t.published),  # ABSTAIN only
    ]
    unavailable: list[UnavailableMetric] = []
    if section is Section.ANSWERABLE:
        entries.append(_binary_entry(MetricName.CITATION_EVIDENCE_ALIGNMENT, section, t.aligned, expected))
        entry, missing = _continuous(
            MetricName.CITATION_PRECISION, section, t.precision, seed, resamples, n_contributing=len(t.precision),
            n_published_without_citation=t.zero_citation,
            n_not_published=sum(1 for r in records if not _published(r)))
        if entry is not None:
            entries.append(entry)
        if missing is not None:
            unavailable.append(missing)
    return entries, unavailable, t


def _behaviour(section: Section, t: _Tally) -> CitationBehaviour:
    total = sum(count * n for count, n in t.count_distribution.items())
    return CitationBehaviour(
        section, t.published, tuple(sorted(t.count_distribution.items())),
        (total / t.published) if t.published else None, t.max_citations if t.published else None, t.cited,
        t.single_document, (t.single_document / t.cited) if t.cited else None)


# ---------- public entry point ----------

def _missing_by_section(records: Sequence[QuestionRecord], gold: Mapping[str, Question],
                        expected_ids: Sequence[str] | None) -> dict[Section, tuple[str, ...]]:
    """Expected questions that have no record, by section (from the dev gold). Nothing is fabricated."""
    if expected_ids is None:
        return {s: () for s in Section}
    expected = list(expected_ids)
    if len(set(expected)) != len(expected):
        raise MetricsError("DUPLICATE_EXPECTED_QUESTION")
    recorded = {r.question_id for r in records}
    if not recorded <= set(expected):
        raise MetricsError("QUESTION_NOT_IN_RUN")
    missing: dict[Section, list[str]] = {s: [] for s in Section}
    for qid in expected:
        if qid in recorded:
            continue
        question = gold.get(qid)
        if question is None:
            raise MetricsError("GOLD_MISSING")
        if question.split != "dev":
            raise MetricsError("NOT_DEV_SPLIT")
        missing[Section.ANSWERABLE if question.answerable else Section.UNANSWERABLE].append(qid)
    return {s: tuple(v) for s, v in missing.items()}


def compute_metrics(records: Sequence[QuestionRecord], gold: Mapping[str, Question], *, seed: int,
                    resamples: int = stats.DEFAULT_RESAMPLES, expected_ids: Sequence[str] | None = None,
                    ) -> MetricsResult:
    """Every metric, descriptive and count for these records. ``expected_ids`` is the run's question list: the
    questions without a record are counted as missing per section (the alignment denominator and the unverified
    bounds use the expected population); without it the expected set is the recorded set. Raises ``MetricsError``
    for records that cannot be scored against the dev gold (a missing, mis-sectioned or non-dev question, a
    duplicate, a record outside the expected set)."""
    records = list(records)
    _check_inputs(records, gold)
    missing = _missing_by_section(records, gold, expected_ids)
    corpus = _corpus_by_document(records)
    by_section = {s: [r for r in records if r.section is s] for s in Section}
    metrics: list[MetricEntry] = []
    extras: list[ExtraMetric] = []
    counts: dict[Section, SectionCounts] = {}
    unavailable: list[UnavailableMetric] = []
    behaviour: dict[Section, CitationBehaviour] = {}
    (context_entries, context_missing, bounds, excluded, scored_zero,
     slices) = _context_metrics(by_section[Section.ANSWERABLE], gold, seed, resamples,
                                len(missing[Section.ANSWERABLE]))
    eligible = context_entries[0].denominator
    metrics.extend(context_entries)
    unavailable.extend(context_missing)
    for section in Section:
        part = by_section[section]
        expected = len(part) + len(missing[section])
        entries, unavailable_here, t = _section_metrics(section, part, gold, corpus, seed, resamples, expected)
        metrics.extend(entries)
        unavailable.extend(unavailable_here)
        extras.append(_extra(INVALID_MARKER_INCIDENCE, section, t.verified_with_invalid_marker, t.verified_published))
        behaviour[section] = _behaviour(section, t)
        categories = {c.value: sum(1 for r in part if r.outcome_category is c) for c in OutcomeCategory}
        o2: dict[str, int] = {}
        for r in part:
            if r.outcome_category is OutcomeCategory.O2_FAILED_NOT_GENERATED:
                key = r.error_code or "unspecified"
                o2[key] = o2.get(key, 0) + 1
        answerable = section is Section.ANSWERABLE
        counts[section] = SectionCounts(
            section=section, expected=expected, recorded=len(part), missing=len(missing[section]),
            missing_ids=missing[section], published=t.published, not_published=len(part) - t.published,
            outcome_categories=categories, o2_error_codes=dict(sorted(o2.items())),
            context_eligible=eligible if answerable else 0, context_scored_zero=scored_zero if answerable else 0,
            context_excluded=excluded if answerable else {}, citations_persisted=t.citations,
            citations_eligible=t.eligible, citations_valid=t.valid, citations_invalid=t.eligible - t.valid,
            citations_unscorable=t.unscorable, cited_questions_unscorable=t.cited_unscorable,
            citations_unresolved=t.unresolved, citations_aligned_pooled=t.aligned_rows,
            citations_pooled_total=t.precision_rows, invalid_markers_removed=t.invalid_markers,
            invalid_markers_verified=t.invalid_markers_verified, abstain=t.abstain, mixed=t.mixed, none=t.none)
    kinds: dict[str, int] = {}
    for record in by_section[Section.UNANSWERABLE]:
        kind = gold[record.question_id].unanswerable_type or "unspecified"
        kinds[kind] = kinds.get(kind, 0) + 1
    slices.extend(SliceSummary(Section.UNANSWERABLE, "unanswerable_type", k, n, False, None)
                  for k, n in sorted(kinds.items()))  # always counts only: the whole section has 10 questions
    ordered = tuple(sorted(metrics, key=lambda m: (m.name.value, m.section.value)))
    return MetricsResult(
        ordered, _descriptives(records), {s: _descriptives(by_section[s]) for s in Section}, counts, tuple(slices),
        tuple(extras), tuple(bounds), tuple(unavailable), {s: _operational(s, by_section[s]) for s in Section},
        behaviour)


__all__ = ["INVALID_MARKER_INCIDENCE", "MIN_SLICE_QUESTIONS", "ONE_OBSERVATION", "CitationBehaviour", "Distribution",
           "ExtraMetric", "LedgerBasis", "MetricsError", "MetricsResult", "Operational", "SectionCounts",
           "SliceSummary", "Timing", "Tokens", "UnavailableMetric", "UnverifiedBounds", "compute_metrics"]
