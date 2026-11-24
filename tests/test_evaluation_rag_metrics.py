"""C11.3: metric calculations, section separation, confidence intervals, small-slice suppression, report validation.

No database, no provider, no dataset files: records are built with the C11.1 test builders and tiny gold questions.

Run focused: pytest tests/test_evaluation_rag_metrics.py --noconftest
"""
import ast
import dataclasses
from pathlib import Path

import pytest

from app.rag.evaluation import rag_baseline as b
from app.rag.evaluation import rag_metrics as m
from app.rag.evaluation import rag_report as r
from app.rag.evaluation import statistics as stats
from app.rag.evaluation.schema import EvidenceUnit, Question, Span
from tests import test_evaluation_rag_report as t

A, U = r.Section.ANSWERABLE, r.Section.UNANSWERABLE
SEED = 20260101
GOOD, BAD = (0, 50), (500, 550)  # a chunk that covers the gold span / one that misses it


def gold_question(qid, answerable=True, qlang="en", slang="en", split="dev", span=(0, 50), utype=None):
    units = ()
    if answerable:
        quote = "x" * (span[1] - span[0])
        units = (EvidenceUnit("u1", (Span("c1:doc", t.h("5"), span[0], span[1], quote, t.h("1")),)),)
    return Question(question_id=qid, split=split, answerable=answerable, question="q?", query_language=qlang,
                    author_type="human", hindi_reviewed=False, units=units, source_language=slang if answerable else None,
                    unanswerable_type=None if answerable else "missing_topic")


def gold_for(ids=t.IDS, slices=None):
    out = {}
    for i, qid in enumerate(ids):
        if i < 26:
            kinds = slices[i] if slices else ("en", "en")
            out[qid] = gold_question(qid, True, *kinds)
        else:
            out[qid] = gold_question(qid, False)
    return out


def src(marker, span):
    return r.ContextSource(marker=marker, chunk_id=100 + marker, document_id=7, corpus_key="c1:doc",
                           chunk_index=marker, start_offset=span[0], end_offset=span[1], page_start=None,
                           page_end=None, source_version=1, source_sha256=t.h("5"), chunk_text_sha256=t.h("f"),
                           span_sha256=t.h("0"))


def cite(marker, span, ordinal=1, **over):
    return t.citation(ordinal=ordinal, marker=marker, chunk_id=100 + marker, chunk_index=marker,
                      start_offset=span[0], end_offset=span[1], **over)


def rec(qid, spans=(GOOD,), cited=(1,), section=A, **over):
    """A published record whose captured context holds ``spans`` (markers 1..n) and cites the given markers."""
    sources = tuple(src(i, s) for i, s in enumerate(spans, 1))
    citations = tuple(cite(mk, spans[mk - 1], ordinal=i) for i, mk in enumerate(cited, 1))
    base = {"capture": t.capture(sources=sources, n=len(sources)), "citations": citations}
    base.update(over)
    return t.answered(qid, section, **base)


def unscorable(qid, section=A, cited=(1,)):
    cap = r.CaptureRecord(r.CaptureStatus.UNVERIFIED_MISMATCH, False, False, (), (), None)
    return t.answered(qid, section, capture=cap, citations=tuple(cite(mk, GOOD, ordinal=i) for i, mk in enumerate(cited, 1)))


def generated_failure(qid, section=A):
    """Generation failed after the model ran (O3); the context was supplied and verified."""
    return t.failed(
        qid, section, outcome_category=r.OutcomeCategory.O3_FAILED_GENERATED_UNPUBLISHED, error_code="invalid_response",
        failure_kind=None, final_attempt_status=r.AttemptStatus.FAILED_WITH_USAGE, capture=t.capture(sources=(src(1, GOOD),), n=1),
        attempts=(t.attempt(status=r.AttemptStatus.FAILED_WITH_USAGE, error_code="invalid_response"),),
        provider_calls=(t.call(result_kind=r.ResultKind.UNUSABLE, error_code="invalid_response"),), db_started_attempts=1)


def metric(result, name, section):
    (entry,) = [e for e in result.metrics if e.name is name and e.section is section]
    return entry


def full_run(**by_id):
    """36 published records: 26 answerable (relevant context, cited) and 10 unanswerable (no citations)."""
    recs = {q: rec(q) for q in t.ANSWERABLE_IDS}
    recs.update({q: t.answered(q, U, citations=(), abstention_class=r.AbstentionClass.NONE) for q in t.UNANSWERABLE_IDS})
    recs.update(by_id)
    return [recs[q] for q in t.IDS]


# ---------------------------------------------------------------- context metrics


def test_context_metrics_use_the_e2_values_and_intervals():
    recs = full_run(**{q: rec(q, (BAD,), cited=()) for q in t.ANSWERABLE_IDS[20:]})  # 6 questions miss the evidence
    result = m.compute_metrics(recs, gold_for(), seed=SEED)
    hit = metric(result, r.MetricName.CONTEXT_HIT, A)
    w = stats.wilson_interval(20, 26)
    assert (hit.numerator, hit.denominator, hit.interval_method) == (20, 26, r.IntervalMethod.WILSON)
    assert (hit.value, hit.ci_low, hit.ci_high) == (w.rate, w.lower, w.upper)
    observations = [(q, 1.0 if i < 20 else 0.0) for i, q in enumerate(t.ANSWERABLE_IDS)]
    bootstrap = stats.bootstrap_mean_interval(observations, SEED, 10_000)
    for name in (r.MetricName.CONTEXT_UNIT_RECALL, r.MetricName.CONTEXT_COVERAGE):
        e = metric(result, name, A)
        assert e.interval_method is r.IntervalMethod.BOOTSTRAP and e.denominator == 26 and e.numerator == 20
        assert (e.value, e.ci_low, e.ci_high) == (bootstrap.mean, bootstrap.lower, bootstrap.upper)


def test_half_coverage_relevance_is_the_e2_rule_unchanged():
    # a 25-character chunk over a 50-character span is exactly half: relevant; 24 characters is not
    recs = full_run(q01=rec("q01", ((0, 25),), cited=()), q02=rec("q02", ((0, 24),), cited=()))
    result = m.compute_metrics(recs, gold_for(), seed=SEED)
    assert metric(result, r.MetricName.CONTEXT_HIT, A).numerator == 25  # q01 hits, q02 does not (24 of 26 others + q01)
    assert metric(result, r.MetricName.CONTEXT_COVERAGE, A).value == pytest.approx((24 + 0.5 + 24 / 50) / 26)


def test_only_the_top_four_captured_chunks_count():
    recs = full_run(q01=rec("q01", (BAD, BAD, BAD, BAD), cited=()))
    cap = recs[0].capture
    assert len(cap.sources) == 4
    result = m.compute_metrics(recs, gold_for(), seed=SEED)
    assert metric(result, r.MetricName.CONTEXT_HIT, A).numerator == 25


def test_context_denominator_has_verified_and_no_context_questions_and_excludes_unverified():
    recs = full_run(q01=generated_failure("q01"), q02=unscorable("q02"), q03=t.failed("q03", A))
    result = m.compute_metrics(recs, gold_for(), seed=SEED)
    hit = metric(result, r.MetricName.CONTEXT_HIT, A)
    # q01: failed generation, context supplied and verified (kept, hits); q03: no context supplied (kept, scores 0);
    # q02: unverified (excluded)
    assert (hit.numerator, hit.denominator) == (24, 25)
    counts = result.counts[A]
    assert (counts.context_eligible, counts.context_scored_zero) == (25, 1)
    assert counts.context_excluded == {"unverified_mismatch": 1}
    for name in (r.MetricName.CONTEXT_UNIT_RECALL, r.MetricName.CONTEXT_COVERAGE):
        e = metric(result, name, A)
        assert (e.denominator, e.numerator) == (25, 24) and e.value == pytest.approx(24 / 25)


def test_no_context_supplied_scores_zero_on_every_context_metric_and_in_every_slice():
    kinds = [("en", "en")] * 26
    recs = full_run(**{q: t.failed(q, A) for q in t.ANSWERABLE_IDS[:3]})
    result = m.compute_metrics(recs, gold_for(slices=kinds), seed=SEED)
    for name in (r.MetricName.CONTEXT_HIT, r.MetricName.CONTEXT_UNIT_RECALL, r.MetricName.CONTEXT_COVERAGE):
        e = metric(result, name, A)
        assert (e.numerator, e.denominator) == (23, 26)
    by = {s.slice_name: s for s in result.slices if s.section is A}
    assert by["en_to_en"].n == 26 and dict(by["en_to_en"].values)["context_hit"] == pytest.approx(23 / 26)


def test_unverified_context_is_reported_with_lower_and_upper_bounds():
    recs = full_run(q01=unscorable("q01"), q02=unscorable("q02"), q03=rec("q03", (BAD,), cited=()))
    result = m.compute_metrics(recs, gold_for(), seed=SEED)
    bounds = {b.name: b for b in result.unverified_bounds}
    assert set(bounds) == {"context_hit", "context_unit_recall", "context_coverage"}
    hit = bounds["context_hit"]  # 23 of 24 scored hit; two unverified questions out of 26
    assert (hit.scored, hit.unverified) == (24, 2)
    assert (hit.lower, hit.upper) == (pytest.approx(23 / 26), pytest.approx(25 / 26))
    assert bounds["context_coverage"].lower == pytest.approx(23 / 26)
    assert bounds["context_coverage"].upper == pytest.approx(25 / 26)
    assert metric(result, r.MetricName.CONTEXT_HIT, A).denominator == 24  # not part of the metric itself


def test_bounds_without_unverified_questions_collapse_to_the_point_estimate():
    result = m.compute_metrics(full_run(), gold_for(), seed=SEED)
    for bound in result.unverified_bounds:
        assert (bound.unverified, bound.lower, bound.upper) == (0, 1.0, 1.0)


def test_context_metrics_are_answerable_only():
    result = m.compute_metrics(full_run(), gold_for(), seed=SEED)
    context = {r.MetricName.CONTEXT_HIT, r.MetricName.CONTEXT_UNIT_RECALL, r.MetricName.CONTEXT_COVERAGE}
    assert {(e.name, e.section) for e in result.metrics if e.name in context} == {(n, A) for n in context}


# ---------------------------------------------------------------- citation metrics


def test_citation_validity_counts_persisted_citations_only_and_has_no_interval():
    bad = rec("q01", (GOOD,), cited=(1,))
    bad = dataclasses.replace(bad, citations=(dataclasses.replace(bad.citations[0], chunk_id=999),))  # not the source
    recs = full_run(q01=bad, q02=rec("q02", (GOOD, GOOD), cited=(1, 2)), q03=rec("q03", cited=()),
                    q04=dataclasses.replace(rec("q04"), invalid_marker_count=3))
    result = m.compute_metrics(recs, gold_for(), seed=SEED)
    v = metric(result, r.MetricName.CITATION_VALIDITY, A)
    # 26 answerable published: q03 has no citation (contributes nothing); q02 has two; q01 one invalid
    assert (v.numerator, v.denominator) == (25 + 1 - 1 + 0, 25 + 1) or (v.numerator, v.denominator) == (25, 26)
    assert v.interval_method is r.IntervalMethod.NONE and v.ci_low is None and v.value == v.numerator / v.denominator
    assert result.counts[A].invalid_markers_removed == 3  # reported separately, not in the denominator


def test_citations_of_unverified_context_are_unscorable_for_validity_but_scored_for_alignment_and_precision():
    recs = full_run(q01=unscorable("q01", cited=(1,)), q02=unscorable("q02", cited=(1,)))
    result = m.compute_metrics(recs, gold_for(), seed=SEED)
    c = result.counts[A]
    assert (c.citations_unscorable, c.cited_questions_unscorable, c.citations_eligible, c.citations_invalid) == (
        2, 2, 24, 0)
    v = metric(result, r.MetricName.CITATION_VALIDITY, A)
    assert (v.numerator, v.denominator) == (24, 24)  # never counted as invalid
    # alignment / precision read the persisted rows: the two unverified answers still count, and are aligned
    a = metric(result, r.MetricName.CITATION_EVIDENCE_ALIGNMENT, A)
    assert (a.numerator, a.denominator) == (26, 26)
    p = metric(result, r.MetricName.CITATION_PRECISION, A)
    assert (p.n_contributing, p.value) == (26, 1.0)
    assert metric(result, r.MetricName.ZERO_CITATION_RATE, A).denominator == 26


def test_alignment_denominator_is_every_answerable_question():
    recs = full_run(q01=rec("q01", (BAD, GOOD), cited=(1,)),  # cites only the irrelevant chunk: not aligned
                    q02=rec("q02", (BAD, GOOD), cited=(1, 2)),  # one relevant row: aligned
                    q03=rec("q03", cited=()),  # published without citations: zero
                    q04=t.failed("q04", A),  # failed: zero
                    q05=generated_failure("q05"))  # generated, unpublished: zero
    e = metric(m.compute_metrics(recs, gold_for(), seed=SEED), r.MetricName.CITATION_EVIDENCE_ALIGNMENT, A)
    w = stats.wilson_interval(22, 26)
    assert (e.numerator, e.denominator, e.value, e.ci_low, e.ci_high) == (22, 26, w.rate, w.lower, w.upper)


def test_alignment_uses_persisted_rows_not_the_captured_sources():
    row = rec("q01").citations[0]
    moved = dataclasses.replace(rec("q01"), citations=(dataclasses.replace(row, start_offset=500, end_offset=550),))
    e = metric(m.compute_metrics(full_run(q01=moved), gold_for(), seed=SEED), r.MetricName.CITATION_EVIDENCE_ALIGNMENT, A)
    assert (e.numerator, e.denominator) == (25, 26)  # the persisted row points outside the gold span


def test_a_document_without_a_corpus_key_is_counted_and_scores_not_relevant():
    row = rec("q01").citations[0]
    stray = dataclasses.replace(rec("q01"), citations=(dataclasses.replace(row, document_id=424242),))
    result = m.compute_metrics(full_run(q01=stray), gold_for(), seed=SEED)
    assert result.counts[A].citations_unresolved == 1
    assert metric(result, r.MetricName.CITATION_EVIDENCE_ALIGNMENT, A).numerator == 25


def test_two_corpus_keys_for_one_document_are_refused():
    other = dataclasses.replace(src(1, GOOD), corpus_key="c2:other")
    recs = full_run(q01=dataclasses.replace(rec("q01"), capture=t.capture(sources=(other,), n=1)))
    with pytest.raises(m.MetricsError) as info:
        m.compute_metrics(recs, gold_for(), seed=SEED)
    assert info.value.code == "DOCUMENT_CORPUS_CONFLICT"


def test_citation_precision_is_macro_averaged_per_question_and_reports_the_pooled_counts():
    recs = full_run(q01=rec("q01", (GOOD, BAD), cited=(1, 2)),  # 1 of 2 relevant: 0.5
                    q02=rec("q02", (GOOD,), cited=(1,)))  # 1 of 1: 1.0
    result = m.compute_metrics(recs, gold_for(), seed=SEED)
    p = metric(result, r.MetricName.CITATION_PRECISION, A)
    values = [0.5] + [1.0] * 25
    expected = stats.bootstrap_mean_interval(list(zip(t.ANSWERABLE_IDS, values)), SEED, 10_000)
    assert p.value == pytest.approx(sum(values) / 26) and p.value != pytest.approx(26 / 27)  # not pooled 26 of 27
    assert (p.ci_low, p.ci_high, p.interval_method) == (expected.lower, expected.upper, r.IntervalMethod.BOOTSTRAP)
    assert (p.n_contributing, p.n_published_without_citation, p.n_not_published) == (26, 0, 0)
    c = result.counts[A]  # pooled counts are descriptive only: 25 + 1 aligned of 25 + 2 citations
    assert (c.citations_aligned_pooled, c.citations_pooled_total) == (26, 27)


def test_precision_includes_unverified_context_and_only_published_cited_questions():
    recs = full_run(q01=unscorable("q01"), q02=rec("q02", cited=()), q03=t.failed("q03", A))
    p = metric(m.compute_metrics(recs, gold_for(), seed=SEED), r.MetricName.CITATION_PRECISION, A)
    assert (p.n_contributing, p.n_published_without_citation, p.n_not_published) == (24, 1, 1)
    assert p.denominator == 24


def test_precision_counts_published_without_citation_and_not_published():
    recs = full_run(q01=rec("q01", cited=()), q02=t.failed("q02", A), q03=generated_failure("q03"))
    p = metric(m.compute_metrics(recs, gold_for(), seed=SEED), r.MetricName.CITATION_PRECISION, A)
    assert (p.n_contributing, p.n_published_without_citation, p.n_not_published) == (23, 1, 2)
    assert p.denominator == 23


def test_precision_without_any_contributing_question_has_no_value_but_keeps_counts():
    recs = [rec(q, cited=()) for q in t.ANSWERABLE_IDS] + full_run()[26:]
    p = metric(m.compute_metrics(recs, gold_for(), seed=SEED), r.MetricName.CITATION_PRECISION, A)
    assert (p.value, p.ci_low, p.n_contributing, p.n_published_without_citation) == (None, None, 0, 26)


def test_one_observation_is_listed_as_unavailable_instead_of_failing_the_report():
    recs = [rec("q01")] + [rec(q, cited=()) for q in t.ANSWERABLE_IDS[1:]] + full_run()[26:]
    result = m.compute_metrics(recs, gold_for(), seed=SEED)
    assert not [e for e in result.metrics if e.name is r.MetricName.CITATION_PRECISION]  # no MetricEntry exists
    (u,) = [x for x in result.unavailable if x.name is r.MetricName.CITATION_PRECISION]
    assert (u.n, u.observed, u.reason) == (1, (("q01", 1.0),), m.ONE_OBSERVATION)
    assert dict(u.counts) == {"n_contributing": 1, "n_not_published": 0, "n_published_without_citation": 25}
    assert len(result.metrics) == 10  # every other metric is still computed


def test_one_observation_in_a_context_metric_is_also_unavailable_not_fabricated():
    # 25 questions with unverified context are excluded, leaving one scored question
    recs = [rec("q01")] + [unscorable(q) for q in t.ANSWERABLE_IDS[1:]] + full_run()[26:]
    result = m.compute_metrics(recs, gold_for(), seed=SEED)
    names = {u.name for u in result.unavailable}
    assert {r.MetricName.CONTEXT_UNIT_RECALL, r.MetricName.CONTEXT_COVERAGE} <= names
    hit = metric(result, r.MetricName.CONTEXT_HIT, A)
    assert (hit.numerator, hit.denominator) == (1, 1)  # a Wilson interval exists for one observation
    bounds = {b.name: b for b in result.unverified_bounds}["context_hit"]
    assert (bounds.lower, bounds.upper) == (pytest.approx(1 / 26), 1.0)


def test_zero_citation_rate_is_independent_of_citation_validity():
    recs = full_run(q01=rec("q01", cited=()), q02=rec("q02", cited=()))
    result = m.compute_metrics(recs, gold_for(), seed=SEED)
    z = metric(result, r.MetricName.ZERO_CITATION_RATE, A)
    assert (z.numerator, z.denominator) == (2, 26) and z.interval_method is r.IntervalMethod.WILSON
    v = metric(result, r.MetricName.CITATION_VALIDITY, A)
    assert (v.numerator, v.denominator) == (24, 24)  # the two uncited answers contribute nothing here


# ---------------------------------------------------------------- phrase-match abstention proxy


def abstaining(qid, section=U):
    return t.answered(qid, section, citations=(), abstention_class=r.AbstentionClass.ABSTAIN,
                      abstention_pattern_ids=("P1",))


def mixed(qid, section=U):
    return t.answered(qid, section, abstention_class=r.AbstentionClass.MIXED, abstention_pattern_ids=("P1",))


def test_abstention_numerator_is_abstain_only_and_mixed_is_a_separate_count():
    recs = full_run(q27=abstaining("q27"), q28=abstaining("q28"), q29=mixed("q29"))
    result = m.compute_metrics(recs, gold_for(), seed=SEED)
    e = metric(result, r.MetricName.PHRASE_MATCH_ABSTENTION_PROXY, U)
    w = stats.wilson_interval(2, 10)
    assert (e.numerator, e.denominator, e.value, e.ci_low) == (2, 10, w.rate, w.lower)  # q29 (MIXED) not counted
    c = result.counts[U]
    assert (c.abstain, c.mixed, c.none) == (2, 1, 7)
    assert metric(result, r.MetricName.PHRASE_MATCH_ABSTENTION_PROXY, A).numerator == 0


def test_unanswerable_metrics_have_their_own_denominators():
    recs = full_run(q27=mixed("q27"), q28=t.failed("q28"))  # q28 is not published
    result = m.compute_metrics(recs, gold_for(), seed=SEED)
    z = metric(result, r.MetricName.ZERO_CITATION_RATE, U)
    assert (z.numerator, z.denominator) == (8, 9)  # q27 is cited; q28 is not published
    assert result.counts[U].not_published == 1
    assert metric(result, r.MetricName.CITATION_VALIDITY, U).denominator == 1


# ---------------------------------------------------------------- integrity, invalid markers, outcomes


def invalid_citation(qid):
    base = rec(qid)
    return dataclasses.replace(base, citations=(dataclasses.replace(base.citations[0], chunk_id=999),))


def test_a_failed_exact_identity_match_stays_in_validity_and_blocks_a_complete_report():
    recs = full_run(q01=invalid_citation("q01"))
    result = m.compute_metrics(recs, gold_for(), seed=SEED)
    v = metric(result, r.MetricName.CITATION_VALIDITY, A)
    assert (v.numerator, v.denominator) == (25, 26) and result.counts[A].citations_invalid == 1
    assert recs[0].citation_violations == 1
    assert r.ReasonCode.CITATION_VIOLATION in r.derive_run_status(t.identity(), tuple(recs), t.INTEGRITY_OK)[1]


def test_invalid_marker_incidence_is_question_level_over_published_verified_questions():
    marked = lambda q, n: dataclasses.replace(rec(q), invalid_marker_count=n)
    recs = full_run(q01=marked("q01", 3), q02=marked("q02", 1), q03=unscorable("q03"), q04=t.failed("q04", A))
    recs[2] = dataclasses.replace(recs[2], invalid_marker_count=5)  # q03: unverified context, excluded from the ratio
    result = m.compute_metrics(recs, gold_for(), seed=SEED)
    (a,) = [e for e in result.extra_metrics if e.section is A]
    w = stats.wilson_interval(2, 24)  # published with verified context: 26 - q03 (unverified) - q04 (failed)
    assert a.name == m.INVALID_MARKER_INCIDENCE
    assert (a.numerator, a.denominator, a.value, a.ci_low, a.ci_high, a.interval_method) == (
        2, 24, w.rate, w.lower, w.upper, r.IntervalMethod.WILSON)
    c = result.counts[A]  # occurrences are reported separately from the question-level metric
    assert (c.invalid_markers_removed, c.invalid_markers_verified) == (9, 4)
    assert not [e for e in result.metrics if e.name.value == m.INVALID_MARKER_INCIDENCE]  # C11.1 has no such name


def test_invalid_marker_incidence_exists_for_both_sections_and_is_not_pooled():
    recs = full_run(q27=dataclasses.replace(t.answered("q27", U, citations=(), abstention_class=r.AbstentionClass.NONE),
                                            invalid_marker_count=2))
    result = m.compute_metrics(recs, gold_for(), seed=SEED)
    by = {e.section: e for e in result.extra_metrics}
    assert (by[A].numerator, by[A].denominator) == (0, 26) and (by[U].numerator, by[U].denominator) == (1, 10)


def test_outcome_distribution_keeps_every_question_and_splits_o2_by_error_code():
    o2 = lambda q, code: t.failed(q, A, error_code=code, failure_kind=None)
    recs = full_run(q01=o2("q01", "internal_error"), q02=o2("q02", "internal_error"), q03=generated_failure("q03"),
                    q27=t.failed("q27"))
    result = m.compute_metrics(recs, gold_for(), seed=SEED)
    c = result.counts[A]
    assert (c.expected, c.recorded, c.missing) == (26, 26, 0) and sum(c.outcome_categories.values()) == 26
    assert c.outcome_categories == {"o1_published": 23, "o2_failed_not_generated": 2,
                                    "o3_failed_generated_unpublished": 1, "o4_uncertain": 0, "o5_anomaly": 0}
    assert c.o2_error_codes == {"internal_error": 2}
    u = result.counts[U]
    assert (u.expected, u.recorded) == (10, 10) and u.outcome_categories["o2_failed_not_generated"] == 1
    assert u.o2_error_codes == {"internal_error": 1}
    assert metric(result, r.MetricName.ZERO_CITATION_RATE, A).denominator == 23  # rates use published; counts use all


# ---------------------------------------------------------------- latency, tokens, citation behaviour


def test_nearest_rank_p90_and_the_distribution_fields():
    d = m._distribution(list(range(1, 11)))
    assert (d.n, d.minimum, d.median, d.p90, d.maximum, d.mean) == (10, 1.0, 5.5, 9.0, 10.0, 5.5)
    assert m._distribution(list(range(1, 12))).p90 == 10.0  # ceil(0.9 * 11) = 10th smallest
    assert m._distribution([7]).p90 == 7.0
    assert m._distribution([]) == m.Distribution(0, None, None, None, None, None)


def raised_question(qid):
    return t.failed(
        qid, A, outcome_category=r.OutcomeCategory.O4_UNCERTAIN, pipeline_outcome=r.PipelineOutcome.FAILED,
        error_code="internal_error", failure_kind=None, final_attempt_status=r.AttemptStatus.UNCERTAIN,
        capture=t.capture(sources=(src(1, GOOD),), n=1),
        attempts=(t.attempt(status=r.AttemptStatus.UNCERTAIN, prompt_tokens=None, completion_tokens=None,
                            charged_tokens=1000, error_code="internal_error"),),
        provider_calls=(t.call(result_kind=r.ResultKind.RAISED, error_code=None, prompt_tokens=None,
                               completion_tokens=None, generate_ms=5000, raised_class="ValueError"),),
        db_started_attempts=1)


def test_generation_latency_counts_only_calls_that_returned_a_result():
    recs = full_run(q01=raised_question("q01"), q02=generated_failure("q02"))
    recs[1] = dataclasses.replace(recs[1], provider_calls=(t.call(result_kind=r.ResultKind.UNUSABLE,
                                                                  error_code="invalid_response", generate_ms=400),))
    result = m.compute_metrics(recs, gold_for(), seed=SEED)
    timing = result.operational[A].timing
    assert timing.raised_calls == 1
    assert timing.generate_result_ms.n == 25 and timing.generate_completed_ms.n == 24
    assert timing.generate_result_ms.maximum == 900.0  # the raised call's 5000 ms is not a generation latency
    assert set(timing.generate_by_kind_ms) == {"completed", "unusable"}
    assert timing.generate_by_kind_ms["unusable"].maximum == 400.0
    assert {d.name: d for d in result.descriptives}[r.DescriptiveName.GENERATE_MS].n == 25 + 10  # report-level set


def test_pipeline_latency_covers_every_question_and_retry_sleep_is_separate():
    recs = full_run(q01=dataclasses.replace(t.failed("q01", A), pipeline_wall_ms=7000, retry_sleep_ms=2000),
                    q02=dataclasses.replace(rec("q02"), retry_sleep_ms=500))
    timing = m.compute_metrics(recs, gold_for(), seed=SEED).operational[A].timing
    assert timing.pipeline_wall_ms.n == 26 and timing.pipeline_wall_ms.maximum == 7000.0
    assert (timing.retry_sleep_ms.n, timing.retry_sleep_ms.maximum, timing.questions_with_retry_sleep) == (26, 2000.0, 2)
    assert timing.generate_result_ms.n == 25  # the failed question has no call and so no generation sample


def test_ledger_charges_are_split_by_usage_reservation_and_zero_charge_basis():
    recs = full_run(q01=raised_question("q01"), q02=t.failed("q02", A))
    tokens = m.compute_metrics(recs, gold_for(), seed=SEED).operational[A].tokens
    assert {b: (x.attempts, x.total_tokens) for b, x in tokens.ledger.items()} == {
        "usage": (24, 24 * 800), "reservation": (1, 1000), "zero_charge": (1, 0)}
    assert tokens.ledger_total == 24 * 800 + 1000
    assert (tokens.observed_prompt.n, tokens.observed_prompt_total, tokens.observed_completion_total) == (
        24, 24 * 700, 24 * 100)  # observed usage is separate from what the ledger charged


def test_citation_behaviour_distribution_mean_maximum_and_single_document_share():
    two_docs = rec("q01", (GOOD, GOOD), cited=(1, 2))
    two_docs = dataclasses.replace(two_docs, citations=(two_docs.citations[0],
                                                        dataclasses.replace(two_docs.citations[1], document_id=8)))
    recs = full_run(q01=two_docs, q02=rec("q02", (GOOD, GOOD, GOOD), cited=(1, 2, 3)), q03=rec("q03", cited=()),
                    q04=t.failed("q04", A))
    b = m.compute_metrics(recs, gold_for(), seed=SEED).citation_behaviour[A]
    assert b.published == 25 and b.count_distribution == ((0, 1), (1, 22), (2, 1), (3, 1))
    assert b.mean_citations == pytest.approx((22 + 2 + 3) / 25) and b.max_citations == 3
    assert (b.cited, b.single_document, b.single_document_share) == (24, 23, pytest.approx(23 / 24))
    assert m.compute_metrics(recs, gold_for(), seed=SEED).citation_behaviour[U].published == 10


def test_citation_behaviour_without_published_answers_has_no_mean():
    recs = [t.failed(q, A) for q in t.ANSWERABLE_IDS] + full_run()[26:]
    b = m.compute_metrics(recs, gold_for(), seed=SEED).citation_behaviour[A]
    assert (b.published, b.mean_citations, b.max_citations, b.single_document_share) == (0, None, None, None)


# ---------------------------------------------------------------- observed total tokens


def with_usage(record, prompt, completion):
    """The record's single call and its succeeded attempt, both reporting this usage."""
    return dataclasses.replace(
        record, provider_calls=(dataclasses.replace(record.provider_calls[0], prompt_tokens=prompt,
                                                    completion_tokens=completion),),
        attempts=(dataclasses.replace(record.attempts[0], prompt_tokens=prompt, completion_tokens=completion,
                                      charged_tokens=prompt + completion),))


def test_observed_total_tokens_are_per_call_sums_with_an_aggregate():
    recs = full_run(q01=with_usage(rec("q01"), 1000, 200), q02=with_usage(rec("q02"), 100, 50))
    tokens = m.compute_metrics(recs, gold_for(), seed=SEED).operational[A].tokens
    per_call = [1200, 150] + [800] * 24  # prompt + completion of each of the 26 calls
    assert tokens.observed_total == m._distribution(per_call)
    assert (tokens.observed_total.n, tokens.observed_total.minimum, tokens.observed_total.maximum) == (26, 150.0, 1200.0)
    assert tokens.observed_total.median == 800.0 and tokens.observed_total.p90 == 800.0
    assert tokens.observed_total_tokens == sum(per_call)
    assert tokens.observed_total_tokens == tokens.observed_prompt_total + tokens.observed_completion_total
    assert tokens.observed_prompt_total == 1000 + 100 + 24 * 700 and tokens.observed_completion_total == 200 + 50 + 24 * 100


def test_calls_without_usage_add_no_observed_total_and_ledger_charges_stay_separate():
    recs = full_run(q01=raised_question("q01"), q02=t.failed("q02", A))
    tokens = m.compute_metrics(recs, gold_for(), seed=SEED).operational[A].tokens
    assert tokens.observed_total.n == 24 and tokens.observed_total_tokens == 24 * 800
    # the raised call's attempt was charged its 1000-token reservation: a ledger charge, not observed usage
    assert tokens.ledger["reservation"].total_tokens == 1000
    assert tokens.ledger_total == 24 * 800 + 1000 != tokens.observed_total_tokens
    unrelated = full_run(q01=raised_question("q01"), q02=t.failed("q02", A))
    assert m.compute_metrics(unrelated, gold_for(), seed=SEED).operational[U].tokens.observed_total.n == 10


def test_observed_total_equals_ledger_only_when_every_attempt_was_charged_its_usage():
    tokens = m.compute_metrics(full_run(), gold_for(), seed=SEED).operational[A].tokens
    assert tokens.observed_total_tokens == tokens.ledger_total == 26 * 800  # here they coincide, by construction
    recs = full_run(q01=raised_question("q01"))
    assert m.compute_metrics(recs, gold_for(), seed=SEED).operational[A].tokens.observed_total_tokens == 25 * 800


# ---------------------------------------------------------------- expected, recorded and missing questions


def without(*ids):
    return [x for x in full_run() if x.question_id not in ids]


def run(recs, **kw):
    return m.compute_metrics(recs, gold_for(), seed=SEED, expected_ids=t.IDS, **kw)


def test_one_missing_answerable_question_is_counted_and_never_fabricated():
    result = run(without("q05"))
    a, u = result.counts[A], result.counts[U]
    assert (a.expected, a.recorded, a.missing, a.missing_ids) == (26, 25, 1, ("q05",))
    assert (u.expected, u.recorded, u.missing, u.missing_ids) == (10, 10, 0, ())
    assert sum(a.outcome_categories.values()) == 25  # recorded outcomes only: the missing one has no category
    assert a.outcome_categories["o1_published"] == 25 and a.not_published == 0
    assert "q05" not in {s for s in a.missing_ids if s != "q05"}


def test_one_missing_unanswerable_question_leaves_the_answerable_section_untouched():
    result = run(without("q27"))
    u = result.counts[U]
    assert (u.expected, u.recorded, u.missing, u.missing_ids) == (10, 9, 1, ("q27",))
    assert sum(u.outcome_categories.values()) == 9
    assert metric(result, r.MetricName.ZERO_CITATION_RATE, U).denominator == 9  # published recorded answers
    a = result.counts[A]
    assert (a.expected, a.recorded, a.missing) == (26, 26, 0)
    alignment = metric(result, r.MetricName.CITATION_EVIDENCE_ALIGNMENT, A)
    assert (alignment.numerator, alignment.denominator) == (26, 26)
    assert {b.missing for b in result.unverified_bounds} == {0}


def test_alignment_keeps_every_expected_answerable_question_in_its_denominator():
    recs = [x for x in full_run(q01=rec("q01", (BAD, GOOD), cited=(1,)), q02=t.failed("q02", A))
            if x.question_id not in ("q03", "q04")]
    e = metric(run(recs), r.MetricName.CITATION_EVIDENCE_ALIGNMENT, A)
    w = stats.wilson_interval(22, 26)  # 26 expected: q03/q04 missing, q01 misaligned, q02 failed: 22 aligned
    assert (e.numerator, e.denominator, e.value, e.ci_low, e.ci_high) == (22, 26, w.rate, w.lower, w.upper)
    without_expected = m.compute_metrics(recs, gold_for(), seed=SEED)  # no expected list: the old, wrong population
    assert metric(without_expected, r.MetricName.CITATION_EVIDENCE_ALIGNMENT, A).denominator == 24


def test_context_eligibility_is_unchanged_by_missing_questions():
    result = run(without("q05", "q06"))
    hit = metric(result, r.MetricName.CONTEXT_HIT, A)
    assert (hit.numerator, hit.denominator) == (24, 24)  # only recorded verified / no-context questions are scored
    assert result.counts[A].context_eligible == 24 and result.counts[A].context_excluded == {}


def test_unverified_bounds_cover_the_expected_population_and_count_missing_separately():
    recs = [x for x in full_run(q01=unscorable("q01")) if x.question_id != "q02"]
    result = run(recs)
    bounds = {b.name: b for b in result.unverified_bounds}
    hit = bounds["context_hit"]  # 24 scored hits; q01 unverified; q02 missing; 26 expected
    assert (hit.scored, hit.unverified, hit.missing) == (24, 1, 1)
    assert (hit.lower, hit.upper) == (pytest.approx(24 / 26), pytest.approx(26 / 26))
    assert result.counts[A].context_excluded == {"unverified_mismatch": 1}  # missing is not listed as unverified
    assert metric(result, r.MetricName.CONTEXT_HIT, A).denominator == 24
    only_missing = run(without("q02")).unverified_bounds[0]
    assert (only_missing.unverified, only_missing.missing, only_missing.lower, only_missing.upper) == (
        0, 1, pytest.approx(25 / 26), 1.0)


def test_missing_questions_never_mix_the_sections():
    result = run(without("q05", "q27", "q28"))
    assert (result.counts[A].missing, result.counts[U].missing) == (1, 2)
    assert metric(result, r.MetricName.CITATION_EVIDENCE_ALIGNMENT, A).denominator == 26
    assert metric(result, r.MetricName.ZERO_CITATION_RATE, U).denominator == 8


def test_expected_ids_are_checked_against_the_records_and_the_dev_gold():
    with pytest.raises(m.MetricsError) as info:
        m.compute_metrics(full_run(), gold_for(), seed=SEED, expected_ids=t.IDS[:-1])  # a record outside the run
    assert info.value.code == "QUESTION_NOT_IN_RUN"
    with pytest.raises(m.MetricsError) as info:
        m.compute_metrics(without("q05"), gold_for(), seed=SEED, expected_ids=[*t.IDS[:-1], t.IDS[0]])
    assert info.value.code == "DUPLICATE_EXPECTED_QUESTION"
    with pytest.raises(m.MetricsError) as info:
        m.compute_metrics(without("q05"), {k: v for k, v in gold_for().items() if k != "q05"}, seed=SEED,
                          expected_ids=t.IDS)
    assert info.value.code == "GOLD_MISSING"
    held_out = {**gold_for(), "q05": gold_question("q05", split="test")}
    with pytest.raises(m.MetricsError) as info:
        m.compute_metrics(without("q05"), held_out, seed=SEED, expected_ids=t.IDS)
    assert info.value.code == "NOT_DEV_SPLIT"


# ---------------------------------------------------------------- section separation


def test_no_metric_pools_the_two_sections():
    recs = full_run(**{q: dataclasses.replace(rec(q, cited=()), outcome_category=r.OutcomeCategory.O1_PUBLISHED)
                       for q in t.ANSWERABLE_IDS[:5]})
    result = m.compute_metrics(recs, gold_for(), seed=SEED)
    keys = [(e.name, e.section) for e in result.metrics]
    assert len(keys) == len(set(keys)) == 3 + 5 + 3  # context x3 (A), A: 5 more, U: 3
    assert {e.section for e in result.metrics if e.name in m.__dict__.get("_NEVER", ())} == set()
    assert metric(result, r.MetricName.ZERO_CITATION_RATE, A).denominator == 26
    assert metric(result, r.MetricName.ZERO_CITATION_RATE, U).denominator == 10
    assert metric(result, r.MetricName.ZERO_CITATION_RATE, A).numerator == 5
    assert metric(result, r.MetricName.ZERO_CITATION_RATE, U).numerator == 10
    assert (result.counts[A].recorded, result.counts[U].recorded) == (26, 10)
    assert set(result.descriptives_by_section) == {A, U}


# ---------------------------------------------------------------- small-slice suppression


def test_slices_below_ten_questions_report_counts_only():
    kinds = [("en", "en")] * 12 + [("hi", "hi")] * 8 + [("en", "hi")] * 6
    result = m.compute_metrics(full_run(), gold_for(slices=kinds), seed=SEED)
    by = {s.slice_name: s for s in result.slices if s.section is A}
    assert (by["en_to_en"].n, by["en_to_en"].estimated) == (12, True)
    assert dict(by["en_to_en"].values)["context_hit"] == 1.0
    for small in ("hi_to_hi", "en_to_hi", "hi_to_en"):
        assert by[small].estimated is False and by[small].values is None
    assert (by["hi_to_hi"].n, by["en_to_hi"].n, by["hi_to_en"].n) == (8, 6, 0)


def test_unanswerable_slices_are_always_counts_only():
    result = m.compute_metrics(full_run(), gold_for(), seed=SEED)
    (only,) = [s for s in result.slices if s.section is U]
    assert (only.slice_kind, only.slice_name, only.n, only.estimated, only.values) == (
        "unanswerable_type", "missing_topic", 10, False, None)


# ---------------------------------------------------------------- descriptives


def test_descriptives_are_plain_statistics_without_thresholds():
    recs = full_run(q01=dataclasses.replace(rec("q01"), pipeline_wall_ms=3000,
                                            provider_calls=(t.call(generate_ms=100),)))
    result = m.compute_metrics(recs, gold_for(), seed=SEED)
    by = {d.name: d for d in result.descriptives}
    gen = by[r.DescriptiveName.GENERATE_MS]
    assert (gen.n, gen.minimum, gen.maximum) == (36, 100.0, 900.0)
    assert gen.mean == pytest.approx((35 * 900 + 100) / 36) and gen.median == 900.0
    assert by[r.DescriptiveName.PIPELINE_WALL_MS].maximum == 3000.0
    assert by[r.DescriptiveName.CHARGED_TOKENS].mean == 800.0 and by[r.DescriptiveName.PROMPT_TOKENS].n == 36
    assert {f.name for f in dataclasses.fields(r.DescriptiveEntry)} == {"name", "n", "mean", "median", "minimum", "maximum"}
    a_only = {d.name: d for d in result.descriptives_by_section[A]}
    assert a_only[r.DescriptiveName.GENERATE_MS].n == 26


def test_even_count_median_and_empty_descriptives():
    assert m._describe(r.DescriptiveName.GENERATE_MS, [1, 2, 3, 10]).median == 2.5
    empty = m._describe(r.DescriptiveName.GENERATE_MS, [])
    assert (empty.n, empty.mean, empty.median) == (0, None, None)


def test_failed_questions_without_a_call_contribute_no_latency_sample():
    recs = full_run(q27=t.failed("q27"))
    gen = {d.name: d for d in m.compute_metrics(recs, gold_for(), seed=SEED).descriptives}[r.DescriptiveName.GENERATE_MS]
    assert gen.n == 35


# ---------------------------------------------------------------- determinism and input checks


def test_same_seed_same_result_and_the_seed_is_used():
    recs = full_run(**{q: rec(q, (BAD,), cited=()) for q in t.ANSWERABLE_IDS[20:]})
    one = m.compute_metrics(recs, gold_for(), seed=SEED)
    assert one == m.compute_metrics(recs, gold_for(), seed=SEED)
    observations = [(q, 1.0 if i < 20 else 0.0) for i, q in enumerate(t.ANSWERABLE_IDS)]
    for seed in (SEED, SEED + 1):
        e = metric(m.compute_metrics(recs, gold_for(), seed=seed), r.MetricName.CONTEXT_COVERAGE, A)
        expected = stats.bootstrap_mean_interval(observations, seed, 10_000)
        assert (e.ci_low, e.ci_high) == (expected.lower, expected.upper)
    with pytest.raises(ValueError):
        m.compute_metrics(recs, gold_for(), seed=-1)


@pytest.mark.parametrize(("mutate", "code"), [
    (lambda g: g.pop("q05"), "GOLD_MISSING"),
    (lambda g: g.update(q05=gold_question("q05", split="test")), "NOT_DEV_SPLIT"),
    (lambda g: g.update(q05=gold_question("q05", answerable=False)), "SECTION_MISMATCH"),
])
def test_records_that_cannot_be_scored_against_the_dev_gold_are_refused(mutate, code):
    gold = gold_for()
    mutate(gold)
    with pytest.raises(m.MetricsError) as info:
        m.compute_metrics(full_run(), gold, seed=SEED)
    assert info.value.code == code


def test_duplicate_records_are_refused():
    with pytest.raises(m.MetricsError):
        m.compute_metrics([rec("q01"), rec("q01")], gold_for(), seed=SEED)


# ---------------------------------------------------------------- purity and frozen inputs


@pytest.mark.parametrize("module", [m, b])
def test_modules_are_pure_and_never_name_the_withheld_split(module):
    source = Path(module.__file__).read_text(encoding="utf-8")
    tree = ast.parse(source)
    imported = {a.name.split(".")[0] for n in ast.walk(tree) if isinstance(n, ast.Import) for a in n.names}
    imported |= {n.module.split(".")[0] for n in ast.walk(tree) if isinstance(n, ast.ImportFrom) and n.module}
    assert not imported & {"sqlalchemy", "requests", "httpx", "groq", "openai", "socket", "subprocess", "os", "pathlib"}
    assert "test.jsonl" not in source and "open(" not in source
    forbidden = {"app.models", "app.core.database", "app.rag.chat_pipeline", "app.rag.chat_provider_groq"}
    assert not any(f in source for f in forbidden)


def test_the_e2_primitives_are_used_not_reimplemented():
    source = Path(m.__file__).read_text(encoding="utf-8")
    for name in ("hit_at_k", "unit_recall_at_k", "evidence_coverage_at_k", "wilson_interval",
                 "bootstrap_mean_interval", "aggregate", "is_relevant"):
        assert name in source
