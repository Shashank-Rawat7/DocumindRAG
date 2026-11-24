"""C11.3: baseline report assembly, derived status, schema validation, markdown rendering. Pure; no DB or provider."""
import dataclasses

import pytest

from app.rag.evaluation import rag_baseline as b
from app.rag.evaluation import rag_metrics as m
from app.rag.evaluation import rag_report as r
from app.rag.evaluation import statistics as stats
from app.rag.evaluation.schema import EvaluationDataError
from tests import test_evaluation_rag_report as t
from tests.test_evaluation_rag_metrics import (
    BAD,
    A,
    U,
    abstaining,
    full_run,
    generated_failure,
    gold_for,
    gold_question,
    invalid_citation,
    metric,
    mixed,
    rec,
    unscorable,
)

# ---------------------------------------------------------------- the report


def baseline(recs=None, **ident_over):
    ident = t.identity(**ident_over)
    return b.build_baseline(ident, full_run() if recs is None else recs, gold_for(), t.INTEGRITY_OK,
                            r.EvidenceRef(t.h("a"), 4096, 100))


def test_a_complete_run_builds_a_valid_baseline_report_that_round_trips():
    result = baseline()
    report = result.report
    assert report.run_status is r.RunStatus.COMPLETE and report.is_v1_baseline and report.reasons == ()
    assert report.metrics == result.metrics.metrics and report.descriptives == result.metrics.descriptives
    assert r.load_report(r.serialize_report(report)) == report
    assert {e.section for e in report.metrics} == {A, U} and len(report.metrics) == 11


def test_the_run_identity_supplies_the_seed_and_resamples():
    recs = full_run(**{q: rec(q, (BAD,), cited=()) for q in t.ANSWERABLE_IDS[20:]})
    ident = t.identity()
    result = baseline(recs)
    observations = [(q, 1.0 if i < 20 else 0.0) for i, q in enumerate(t.ANSWERABLE_IDS)]
    expected = stats.bootstrap_mean_interval(observations, ident.bootstrap_seed, ident.bootstrap_resamples)
    e = metric(result.metrics, r.MetricName.CONTEXT_COVERAGE, A)
    assert (e.ci_low, e.ci_high) == (expected.lower, expected.upper)


def test_status_is_derived_and_an_incomplete_run_is_not_the_baseline():
    recs = [q for q in full_run() if q.question_id != "q05"]
    result = baseline(recs)
    assert result.report.run_status is r.RunStatus.INCOMPLETE and not result.report.is_v1_baseline
    assert r.ReasonCode.MISSING_QUESTIONS in result.report.reasons
    assert "question_id" not in b.build_baseline.__code__.co_varnames[:6]
    assert not any("status" in name for name in b.build_baseline.__code__.co_varnames[:5])  # no caller-set status


def test_unverified_context_is_reported_in_the_status_not_hidden_in_the_metrics():
    result = baseline(full_run(q01=unscorable("q01")))
    assert result.report.run_status is r.RunStatus.COMPLETE_WITH_UNVERIFIED_CONTEXT
    assert result.metrics.counts[A].context_excluded == {"unverified_mismatch": 1}


def test_a_record_outside_the_run_is_refused():
    outsider = rec("q99")
    with pytest.raises(m.MetricsError) as info:
        b.build_baseline(t.identity(), [*full_run(), outsider], {**gold_for(), "q99": gold_question("q99")},
                         t.INTEGRITY_OK, r.EvidenceRef(t.h("a"), 4096, 1))
    assert info.value.code == "QUESTION_NOT_IN_RUN"


def test_a_tampered_metric_is_refused_by_the_report_schema():
    result = baseline()
    first = result.metrics.metrics[0]
    with pytest.raises(EvaluationDataError):
        dataclasses.replace(first, value=1.5)
    with pytest.raises(EvaluationDataError):
        dataclasses.replace(result.report, metrics=(first, first))


def test_markdown_shows_the_sections_separately_and_no_thresholds():
    text = b.render_markdown(baseline(full_run(q27=abstaining("q27"))))
    assert "## Answerable section (26 expected questions)" in text and "## Unanswerable section (10 expected questions)" in text
    assert text.index("## Answerable") < text.index("## Unanswerable")
    assert "official V1 baseline: yes" in text and "not the official V1 baseline" not in text
    assert "heuristic phrase match" in text and "counts only" in text
    for word in ("threshold", "pass/fail", "target", "SLA"):
        assert word not in text
    incomplete = b.render_markdown(baseline([q for q in full_run() if q.question_id != "q05"]))
    assert "not the official V1 baseline" in incomplete and "official V1 baseline: no" in incomplete




# ---------------------------------------------------------------- the review corrections in the report


def test_a_citation_that_fails_exact_identity_makes_the_report_incomplete_and_is_called_out():
    result = baseline(full_run(q01=invalid_citation("q01")))
    assert result.report.run_status is r.RunStatus.INCOMPLETE and not result.report.is_v1_baseline
    assert r.ReasonCode.CITATION_VIOLATION in result.report.reasons
    text = b.render_markdown(result)
    assert "not the official V1 baseline" in text and "fail exact source identity" in text


def test_the_markdown_shows_every_added_definition():
    recs = full_run(q01=unscorable("q01"), q27=abstaining("q27"), q28=mixed("q28"), q02=generated_failure("q02"),
                    q03=t.failed("q03", A))
    text = b.render_markdown(baseline(recs))
    for needle in ("invalid_marker_incidence", "missing question(s) scored 0 / 1 over 26 expected", "O2 by error code",
                   "p90 (nearest rank)", "ledger charge, usage basis", "ledger charge, reservation basis",
                   "ledger charge, zero_charge basis", "retry sleep, all questions", "citation behaviour",
                   "mixed is not in the numerator", "pooled aligned/total citations (descriptive only)",
                   "scored 0); unverified context excluded", "generation, completed calls"):
        assert needle in text, needle
    assert text.count("## Answerable section") == 1 and text.count("## Unanswerable section") == 1


def test_a_single_precision_observation_still_yields_a_valid_report_without_that_entry():
    recs = [rec("q01")] + [rec(q, cited=()) for q in t.ANSWERABLE_IDS[1:]] + full_run()[26:]
    result = baseline(recs)
    assert not [e for e in result.report.metrics if e.name is r.MetricName.CITATION_PRECISION]
    assert r.load_report(r.serialize_report(result.report)) == result.report
    assert "citation_precision: not available (ONE_OBSERVATION_NO_BOOTSTRAP; n=1" in b.render_markdown(result)


def test_the_report_keeps_only_c11_1_metric_names_and_the_new_figures_stay_auxiliary():
    result = baseline()
    assert {e.name for e in result.report.metrics} <= set(r.MetricName)
    assert {e.name for e in result.metrics.extra_metrics} == {"invalid_marker_incidence"}
    assert len(result.metrics.unverified_bounds) == 3 and result.metrics.operational and result.metrics.citation_behaviour


# ---------------------------------------------------------------- incomplete runs: missing questions


def without(*ids):
    return [x for x in full_run() if x.question_id not in ids]


def test_a_missing_answerable_question_keeps_the_run_incomplete_and_the_alignment_denominator_at_26():
    result = baseline(without("q05"))
    report = result.report
    assert report.run_status is r.RunStatus.INCOMPLETE and not report.is_v1_baseline
    assert r.ReasonCode.MISSING_QUESTIONS in report.reasons and len(report.questions) == 35
    assert r.load_report(r.serialize_report(report)) == report  # no record was invented to fill the gap
    assert "q05" not in {q.question_id for q in report.questions}
    alignment = metric(result.metrics, r.MetricName.CITATION_EVIDENCE_ALIGNMENT, A)
    assert (alignment.numerator, alignment.denominator) == (25, 26)
    c = result.metrics.counts[A]
    assert (c.expected, c.recorded, c.missing, c.missing_ids) == (26, 25, 1, ("q05",))
    assert sum(c.outcome_categories.values()) == 25
    assert result.metrics.counts[U].missing == 0


def test_a_missing_unanswerable_question_is_reported_in_its_own_section():
    result = baseline(without("q27"))
    assert result.report.run_status is r.RunStatus.INCOMPLETE
    assert r.ReasonCode.MISSING_QUESTIONS in result.report.reasons
    c = result.metrics.counts[U]
    assert (c.expected, c.recorded, c.missing, c.missing_ids) == (10, 9, 1, ("q27",))
    assert result.metrics.counts[A].missing == 0
    assert metric(result.metrics, r.MetricName.CITATION_EVIDENCE_ALIGNMENT, A).denominator == 26


def test_missing_questions_with_unverified_context_report_both_counts_in_the_bounds():
    result = baseline([x for x in full_run(q01=unscorable("q01")) if x.question_id != "q02"])
    assert result.report.run_status is r.RunStatus.INCOMPLETE
    assert {r.ReasonCode.MISSING_QUESTIONS, r.ReasonCode.UNVERIFIED_CONTEXT} <= set(result.report.reasons)
    hit = {x.name: x for x in result.metrics.unverified_bounds}["context_hit"]
    assert (hit.scored, hit.unverified, hit.missing) == (24, 1, 1)
    assert (hit.lower, hit.upper) == (24 / 26, 1.0)


def test_the_markdown_names_the_missing_questions_without_assigning_an_outcome():
    text = b.render_markdown(baseline(without("q05", "q27")))
    assert "- questions recorded: 34 of 36 expected" in text
    assert "- answerable: expected 26; recorded 25; missing 1 (q05)" in text
    assert "- unanswerable: expected 10; recorded 9; missing 1 (q27)" in text
    assert "MISSING 1 (q05: no record, no outcome category)" in text
    assert "MISSING 1 (q27: no record, no outcome category)" in text
    assert "unrecorded (missing): 1" in text and "not the official V1 baseline" in text
    assert "1 missing question(s) scored 0 / 1 over 26 expected" in text
    complete = b.render_markdown(baseline())
    assert "MISSING 0" in complete and "no record, no outcome category" not in complete


def test_gold_sections_that_disagree_with_the_run_identity_are_refused():
    gold = {**gold_for(), "q27": gold_question("q27", answerable=True)}  # q27 is missing, so only the gold decides
    with pytest.raises(m.MetricsError) as info:
        b.build_baseline(t.identity(), without("q27"), gold, t.INTEGRITY_OK, r.EvidenceRef(t.h("a"), 4096, 1))
    assert info.value.code == "EXPECTED_SECTION_COUNT_MISMATCH"


def test_the_markdown_shows_the_observed_total_token_figures_next_to_the_ledger():
    text = b.render_markdown(baseline())
    assert "observed total tokens per call (prompt + completion)" in text
    assert "observed total 20800" in text  # 26 answerable calls x 800
    assert "observed usage and ledger charges are separate measures" in text
