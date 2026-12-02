"""C11.3: assembles and validates the V1 RAG baseline report from C11.2 records, and renders its summary.

``build_baseline`` computes the metrics (``rag_metrics``) and constructs the C11.1 ``RagBaselineReport``. The run
status, its reasons and the baseline flag are derived by C11.1 from the records, identity and integrity data, never
taken from the caller, so an incomplete run cannot claim to be the official baseline. The bootstrap seed and the
resample count come from the run identity (the recorded values), not from a separate argument.

``render_markdown`` returns the human-readable summary as a string: it writes no file and reads none. The two
sections are always shown in separate tables. Latency and token usage are descriptive; no thresholds appear.
"""
from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass

from app.rag.evaluation.rag_metrics import (
    CitationBehaviour,
    Distribution,
    ExtraMetric,
    MetricsError,
    MetricsResult,
    Operational,
    compute_metrics,
)
from app.rag.evaluation.rag_report import (
    REPORT_FORMAT,
    REPORT_KIND,
    REPORT_LABEL,
    DescriptiveEntry,
    EvidenceRef,
    MetricEntry,
    QuestionRecord,
    RagBaselineReport,
    RagRunIdentity,
    RunIntegrity,
    RunStatus,
    Section,
    derive_counters,
    derive_run_status,
)
from app.rag.evaluation.schema import Question


@dataclass(frozen=True, slots=True)
class BaselineResult:
    report: RagBaselineReport
    metrics: MetricsResult  # the same entries as the report, plus the counts and slices the schema has no field for


def build_baseline(identity: RagRunIdentity, records: Sequence[QuestionRecord], gold: Mapping[str, Question],
                   integrity: RunIntegrity, evidence: EvidenceRef) -> BaselineResult:
    questions = tuple(records)
    unknown = {q.question_id for q in questions} - set(identity.question_ids)
    if unknown:
        raise MetricsError("QUESTION_NOT_IN_RUN")
    # The expected question list is the run identity's: missing questions stay missing (no record is invented).
    result = compute_metrics(questions, gold, seed=identity.bootstrap_seed, resamples=identity.bootstrap_resamples,
                             expected_ids=identity.question_ids)
    expected_counts = (result.counts[Section.ANSWERABLE].expected, result.counts[Section.UNANSWERABLE].expected)
    if expected_counts != (identity.answerable_count, identity.unanswerable_count):
        raise MetricsError("EXPECTED_SECTION_COUNT_MISMATCH")  # the gold sections disagree with the run identity
    status, reasons = derive_run_status(identity, questions, integrity)
    report = RagBaselineReport(
        report_format=REPORT_FORMAT, report_kind=REPORT_KIND, label=REPORT_LABEL, identity=identity,
        counters=derive_counters(questions), questions=questions, integrity=integrity, metrics=result.metrics,
        descriptives=result.descriptives, evidence=evidence, run_status=status, reasons=reasons,
        is_v1_baseline=status is RunStatus.COMPLETE)
    return BaselineResult(report, result)


# ---------- the markdown summary ----------

def _fmt(value: float | None, digits: int = 3) -> str:
    return "n/a" if value is None else f"{value:.{digits}f}"


def _metric_row(m: MetricEntry) -> str:
    interval = "none" if m.ci_low is None else f"{_fmt(m.ci_low)} - {_fmt(m.ci_high)} ({m.interval_method.value})"
    extra = ""
    if m.n_contributing is not None:
        extra = (f" contributing {m.n_contributing}; published without citation {m.n_published_without_citation};"
                 f" not published {m.n_not_published}")
    return f"| {m.name.value} | {m.numerator}/{m.denominator} | {_fmt(m.value)} | {interval} |{extra} |"


def _descriptive_rows(entries: Sequence[DescriptiveEntry]) -> list[str]:
    return [f"| {d.name.value} | {d.n} | {_fmt(d.mean, 1)} | {_fmt(d.median, 1)} | {_fmt(d.minimum, 1)} |"
            f" {_fmt(d.maximum, 1)} |" for d in entries]


def _dist_row(label: str, d: Distribution) -> str:
    return (f"| {label} | {d.n} | {_fmt(d.mean, 1)} | {_fmt(d.minimum, 1)} | {_fmt(d.median, 1)} | "
            f"{_fmt(d.p90, 1)} | {_fmt(d.maximum, 1)} |")


_DIST_HEAD = ["| measure | n | mean | min | median | p90 (nearest rank) | max |", "|---|---|---|---|---|---|---|"]


def _extra_row(e: ExtraMetric) -> str:
    interval = "none" if e.ci_low is None else f"{_fmt(e.ci_low)} - {_fmt(e.ci_high)} ({e.interval_method.value})"
    return f"| {e.name} | {e.numerator}/{e.denominator} | {_fmt(e.value)} | {interval} |"


def _operational_lines(op: Operational) -> list[str]:
    t, k = op.timing, op.tokens
    lines = ["", "Latency (ms) and tokens, descriptive only:", ""] + _DIST_HEAD
    lines.append(_dist_row("generation, calls that returned a result", t.generate_result_ms))
    lines.append(_dist_row("generation, completed calls", t.generate_completed_ms))
    lines += [_dist_row(f"generation, result kind {kind}", d) for kind, d in sorted(t.generate_by_kind_ms.items())]
    lines.append(_dist_row("pipeline wall, all questions", t.pipeline_wall_ms))
    lines.append(_dist_row("retry sleep, all questions", t.retry_sleep_ms))
    lines.append(_dist_row("observed prompt tokens (provider usage)", k.observed_prompt))
    lines.append(_dist_row("observed completion tokens (provider usage)", k.observed_completion))
    lines.append(_dist_row("observed total tokens per call (prompt + completion)", k.observed_total))
    lines += [_dist_row(f"ledger charge, {name} basis ({b.attempts} attempts, total {b.total_tokens})",
                        b.distribution) for name, b in k.ledger.items()]
    lines.append("")
    lines.append(f"calls that raised (no result, no generation latency): {t.raised_calls}; questions with retry "
                 f"sleep: {t.questions_with_retry_sleep}; observed tokens prompt {k.observed_prompt_total} / "
                 f"completion {k.observed_completion_total}; observed total {k.observed_total_tokens}; ledger charged total "
                 f"{k.ledger_total} (observed usage and ledger charges are separate measures)")
    return lines


def _behaviour_line(b: CitationBehaviour) -> str:
    dist = ", ".join(f"{count} citations: {n}" for count, n in b.count_distribution) or "none"
    return (f"citation behaviour (descriptive): published answers {b.published}; distribution [{dist}]; "
            f"mean {_fmt(b.mean_citations)}; max {b.max_citations}; cited answers {b.cited}; all citations from one "
            f"document {b.single_document} (share {_fmt(b.single_document_share)})")


def render_markdown(result: BaselineResult) -> str:
    report, m = result.report, result.metrics
    official = "yes" if report.is_v1_baseline else "no"
    lines = [f"# {report.label}", ""]
    lines.append(f"- run status: **{report.run_status.value}** (official V1 baseline: {official})")
    lines.append(f"- reasons: {', '.join(r.value for r in report.reasons) or 'none'}")
    lines.append(f"- questions recorded: {len(report.questions)} of {len(report.identity.question_ids)} expected")
    for section in Section:
        c = m.counts[section]
        lines.append(f"- {section.value}: expected {c.expected}; recorded {c.recorded}; missing {c.missing}"
                     + (f" ({', '.join(c.missing_ids)})" if c.missing_ids else ""))
    lines.append(f"- provider calls started: {report.counters.provider_calls_started} of "
                 f"{report.counters.provider_call_cap}; refused invocations: {report.counters.refused_invocations}")
    lines += [""]
    if not report.is_v1_baseline:
        lines += ["> This run is not the official V1 baseline; the figures below describe what was recorded.", ""]
    for section in Section:
        c = m.counts[section]
        lines += [f"## {section.value.capitalize()} section ({c.expected} expected questions)", ""]
        lines.append(f"expected {c.expected}; recorded {c.recorded}; MISSING {c.missing}"
                     + (f" ({', '.join(c.missing_ids)}: no record, no outcome category)" if c.missing else ""))
        lines.append(f"published {c.published}; recorded but not published {c.not_published}")
        lines.append(f"recorded outcomes ({c.recorded} questions): {c.outcome_categories}; "
                     f"O2 by error code: {c.o2_error_codes or 'none'}; unrecorded (missing): {c.missing}")
        lines.append("")
        lines += ["| metric | numerator/denominator | value | 95% interval |", "|---|---|---|---|"]
        lines += [_metric_row(e) for e in report.metrics if e.section is section]
        lines += [_extra_row(e) for e in m.extra_metrics if e.section is section]
        lines += [""]
        for u in (x for x in m.unavailable if x.section is section):
            observed = ", ".join(f"{q}={_fmt(v)}" for q, v in u.observed)
            lines.append(f"- {u.name.value}: not available ({u.reason}; n={u.n}; observed {observed}; "
                         f"{dict(u.counts)})")
        lines.append(f"citations: persisted {c.citations_persisted}; eligible {c.citations_eligible}; "
                     f"valid {c.citations_valid}; invalid {c.citations_invalid}; unscorable {c.citations_unscorable}")
        lines.append(f"invalid-marker occurrences: {c.invalid_markers_removed} in published answers "
                     f"({c.invalid_markers_verified} with verified context; a syntactic count, "
                     "not a measure of grounding or hallucination)")
        lines.append(f"phrase-match proxy: abstain {c.abstain} (numerator); mixed {c.mixed}; none {c.none} "
                     "(a heuristic phrase match, not a correctness metric; mixed is not in the numerator)")
        if c.citations_invalid:
            lines.append(f"**citation integrity: {c.citations_invalid} persisted citation(s) fail exact source "
                         "identity; the run cannot be complete**")
        if section is Section.ANSWERABLE:
            lines.append(f"context metrics: {c.context_eligible} questions scored ({c.context_scored_zero} with no "
                         f"context supplied, scored 0); unverified context excluded {c.context_excluded}")
            for b in m.unverified_bounds:
                lines.append(f"- {b.name} with {b.unverified} unverified and {b.missing} missing question(s) scored "
                             f"0 / 1 over {b.scored + b.unverified + b.missing} expected: "
                             f"{_fmt(b.lower)} - {_fmt(b.upper)} (bounds, not a confidence interval)")
            lines.append(f"alignment and precision use the persisted citation rows; unresolved documents "
                         f"{c.citations_unresolved}; pooled aligned/total citations (descriptive only): "
                         f"{c.citations_aligned_pooled}/{c.citations_pooled_total}")
        lines += ["", _behaviour_line(m.citation_behaviour[section])]
        lines += _operational_lines(m.operational[section])
        lines += ["", f"slices ({section.value}):"]
        for s in (x for x in m.slices if x.section is section):
            if s.estimated and s.values:
                detail = "; " + ", ".join(f"{k} {_fmt(v)}" for k, v in s.values)
            else:
                detail = " (counts only: fewer than 10 questions)"
            lines.append(f"- {s.slice_kind} {s.slice_name}: n={s.n}{detail}")
        lines.append("")
    lines += ["## All questions (operational descriptives; the report schema keeps one set)", ""]
    lines += ["| descriptive | n | mean | median | min | max |", "|---|---|---|---|---|---|"]
    lines += _descriptive_rows(report.descriptives)
    lines.append("")
    return "\n".join(lines)
