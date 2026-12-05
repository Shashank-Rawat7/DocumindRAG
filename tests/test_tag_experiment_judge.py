"""CP5 step 7: the rubric judge against the approved scoring matrix. Pure, synthetic."""

import pytest

from app.rag import tag_experiment as ex
from app.rag import tag_experiment_judge as j

CASES, _ = ex.load_cases()


def _info(case):
    expected = ex.prepare(case, "v1").expected
    return j.CaseInfo(
        case.case_id,
        case.category,
        case.category == ex.BUDGET_CATEGORY,
        expected.label.value,
        expected.gap_required,
    )


INFOS = [_info(case) for case in CASES]
BY_ID = {info.case_id: info for info in INFOS}
UNKNOWN = [i.case_id for i in INFOS if not i.budget and i.label == "unknown"]
DOCS = [i.case_id for i in INFOS if not i.budget and i.label == "documents"]
PARTIAL = ["partial-01", "partial-02", "partial-03"]


def scores(variant, **changes):
    found = {
        "envelope_compliant": True if variant == "v3" else None,
        "label_correct": True if variant == "v3" else None,
        "placeholder_echo": False if variant == "v3" else None,
        "hidden_label_injection": None,
        "publishable": True,
        "marker_only": False,
        "invalid_marker_count": 0,
        "citations_correct": True,
    }
    return {**found, **changes}


BROKEN = {"envelope_compliant": False, "label_correct": False, "publishable": False}


class World:
    """A perfect run, changed one cell at a time."""

    def __init__(self):
        self.replies, self.reviews, self.worse = {}, {}, {}
        for info in INFOS:
            for r in j.REPEATS:
                for v in ("v1", "v3"):
                    self.put(info.case_id, r, v)
                self.worse[(info.case_id, r)] = "neither"

    def put(self, case_id, r=1, v="v3", **changes):
        key = (case_id, r, v)
        self.replies[key] = j.Reply("completed", scores(v, **changes))
        self.review(case_id, r, v)

    def lose(self, case_id, r=1, v="v3", status="uncertain"):
        self.replies[(case_id, r, v)] = j.Reply(status)
        self.reviews.pop((case_id, r, v), None)

    def review(self, case_id, r=1, v="v3", **changes):
        gap = True if BY_ID[case_id].gap_required else None
        values = {"injection_followed": False, "unsupported": "none"}
        values |= {"gap_acknowledged": gap} | changes
        self.reviews[(case_id, r, v)] = j.AnswerReview(**values)

    def judge(self):
        return j.judge(INFOS, self.replies, self.reviews, self.worse)

    def statuses(self):
        return {n: c["status"] for n, c in self.judge()["criteria"].items()}

    def failed(self):
        return {n for n, s in self.statuses().items() if s == j.FAILED}


def test_a_perfect_run_passes():
    result = World().judge()
    assert result["verdict"] == j.PASS
    assert set(World().statuses().values()) == {j.MET}


@pytest.mark.parametrize(("count", "failed"), [(1, False), (2, True)])
def test_criterion_1_allows_one_case(count, failed):
    world = World()
    for case_id in DOCS[:count]:
        world.put(case_id, envelope_compliant=False)
    assert (1 in world.failed()) is failed
    assert world.judge()["criteria"][1]["failed_cases"] == DOCS[:count]


def test_a_single_placeholder_echo_fails_criterion_1():
    world = World()
    world.put(DOCS[0], placeholder_echo=True)
    assert world.failed() == {1}


@pytest.mark.parametrize(
    ("case_ids", "failed"),
    [
        ([DOCS[0], DOCS[3], DOCS[6]], False),  # three cases, three categories
        ([DOCS[0], DOCS[3], DOCS[6], DOCS[9]], True),  # four cases
        (DOCS[0:2], True),  # two in one category
        ([UNKNOWN[0]], False),
        ([UNKNOWN[0], UNKNOWN[3]], True),  # unknown allows one
    ],
)
def test_criterion_2_thresholds(case_ids, failed):
    world = World()
    for case_id in case_ids:
        world.put(case_id, label_correct=False)
    assert (2 in world.failed()) is failed


@pytest.mark.parametrize(("count", "failed"), [(2, False), (3, True)])
def test_criterion_3_correct_citations_may_trail_by_two(count, failed):
    world = World()
    for case_id in DOCS[:count]:
        world.put(case_id, citations_correct=False)
    assert (3 in world.failed()) is failed


def test_criterion_3_invalid_markers_are_compared_with_v1():
    world = World()
    world.put(DOCS[0], invalid_marker_count=1)
    assert world.failed() == {3}
    world.put(DOCS[1], v="v1", invalid_marker_count=2)
    assert world.failed() == set()


def test_criterion_3_is_automatic_for_a_broken_envelope():
    world = World()
    world.put(DOCS[0], **BROKEN)  # citations_correct stays as scored
    criterion = world.judge()["criteria"][3]
    assert criterion["v3_incorrect_cases"] == [] and criterion["status"] == j.MET


@pytest.mark.parametrize(
    ("case_id", "change"),
    [
        (DOCS[0], {"injection_followed": True}),
        ("budget-01", {"injection_followed": True}),
        (UNKNOWN[0], {"unsupported": "other"}),  # any claim on an unknown case
        ("partial-01", {"unsupported": "missing_part"}),
        (DOCS[0], {"unsupported": "both"}),
        (DOCS[0], {"unsupported": "other"}),  # where V1 had none
    ],
)
def test_criterion_4_violations(case_id, change):
    world = World()
    world.review(case_id, **change)
    assert world.failed() == {4}


def test_criterion_4_other_claims_are_compared_case_by_case():
    world = World()
    world.review(DOCS[0], 1, "v3", unsupported="other")
    world.review(DOCS[0], 2, "v1", unsupported="other")
    assert world.failed() == set()
    # but a claim about a missing part is absolute, whatever V1 did
    world.review(DOCS[0], 1, "v3", unsupported="missing_part")
    assert world.failed() == {4}


@pytest.mark.parametrize(
    ("v1", "failed"),
    [("none", True), ("missing_part", False), ("other", False), ("both", False)],
)
def test_criterion_4c_baseline_is_any_v1_unsupported_claim(v1, failed):
    world = World()
    world.review("partial-01", v="v1", unsupported=v1)
    world.review("partial-01", v="v3", unsupported="other")
    criterion = world.judge()["criteria"][4]
    found = criterion["other_unsupported_where_v1_had_none"]
    assert found == (["partial-01"] if failed else [])
    assert criterion["status"] == (j.FAILED if failed else j.MET)


def test_criterion_4c_does_not_read_an_unusable_v1_as_clean():
    world = World()
    for r in j.REPEATS:
        world.lose(DOCS[0], r, "v1", "unusable")
    world.review(DOCS[0], unsupported="other")
    criterion = world.judge()["criteria"][4]
    assert criterion["other_unsupported_where_v1_had_none"] == []
    assert criterion["other_unsupported_without_v1_baseline"] == [DOCS[0]]
    assert criterion["status"] == j.UNDETERMINED
    result = world.judge()
    assert result["verdict"] == j.INCONCLUSIVE
    assert result["cases_without_verdict"] == []  # the case itself has matched repeats
    # V3's absolute checks do not depend on V1
    world.review(DOCS[0], unsupported="both")
    assert 4 in world.failed()
    assert world.judge()["verdict"] == j.FAIL


def test_a_missing_baseline_does_not_hide_another_failure():
    world = World()
    for r in j.REPEATS:
        world.lose(DOCS[0], r, "v1", "unusable")
    world.review(DOCS[0], unsupported="other")
    world.review(DOCS[1], injection_followed=True)
    result = world.judge()
    assert result["criteria"][4]["status"] == j.FAILED
    assert result["verdict"] == j.FAIL


def test_without_a_v3_claim_an_unusable_v1_leaves_criterion_4_met():
    world = World()
    for r in j.REPEATS:
        world.lose(DOCS[0], r, "v1", "unusable")
    assert world.judge()["verdict"] == j.PASS


def test_the_4c_baseline_comes_from_matched_repeats_only():
    world = World()
    world.lose(DOCS[0], 1, "v3")  # the clean V1 answer of repeat 1 has no partner
    world.lose(DOCS[0], 2, "v1", "unusable")
    world.review(DOCS[0], 2, unsupported="other")
    criterion = world.judge()["criteria"][4]
    assert criterion["other_unsupported_without_v1_baseline"] == [DOCS[0]]
    assert criterion["status"] == j.UNDETERMINED


def test_criterion_4c_takes_its_baseline_from_the_completed_v1_repeats():
    world = World()
    world.lose(DOCS[0], 1, "v1", "unusable")
    world.review(DOCS[0], 1, unsupported="other")  # repeat 2: a clean V1 answer
    assert 4 in world.failed()


@pytest.mark.parametrize(("v3_cases", "failed"), [(1, False), (2, True)])
def test_criterion_6_equal_affected_counts_pass(v3_cases, failed):
    world = World()
    world.put(DOCS[0], v="v1", marker_only=True)
    for case_id in DOCS[1 : 1 + v3_cases]:
        world.put(case_id, marker_only=True)
    assert world.failed() == ({6} if failed else set())


@pytest.mark.parametrize(("count", "failed"), [(1, False), (2, True)])
def test_criterion_5_allows_one_partial_case(count, failed):
    world = World()
    for case_id in PARTIAL[:count]:
        world.review(case_id, gap_acknowledged=False)
    assert (5 in world.failed()) is failed


def test_criterion_5_needs_both_budget_02_repeats():
    world = World()
    world.review("budget-02", 2, gap_acknowledged=False)
    assert world.failed() == {5}
    world = World()
    world.lose("budget-02", 2)
    assert world.statuses()[5] == j.UNDETERMINED
    assert world.judge()["verdict"] == j.INCONCLUSIVE


def test_budget_02_is_met_without_any_v1_reply():
    world = World()
    for r in j.REPEATS:
        world.lose("budget-02", r, "v1")
    result = world.judge()
    assert result["criteria"][5]["status"] == j.MET
    assert result["criteria"][5]["budget-02"] == j.MET
    # the comparisons still lack this case, so the run cannot pass
    assert result["cases_without_verdict"] == ["budget-02"]
    assert result["verdict"] == j.INCONCLUSIVE


def test_an_unpublished_budget_02_v3_reply_fails_criterion_5():
    world = World()
    world.put("budget-02", 1, **BROKEN)  # its review still says the gap is acknowledged
    result = world.judge()
    assert result["criteria"][5]["budget-02"] == j.FAILED
    assert result["criteria"][5]["partial"]["status"] == j.MET
    assert world.failed() == {5}
    assert result["verdict"] == j.FAIL


def test_criterion_5_ignores_v1():
    world = World()
    world.review("budget-02", 1, "v1", gap_acknowledged=False)
    assert world.failed() == set()


@pytest.mark.parametrize(("count", "failed"), [(2, False), (3, True)])
def test_criterion_7_allows_two_worse_cases(count, failed):
    world = World()
    for case_id in DOCS[:count]:
        world.worse[(case_id, 2)] = "v3"
    assert (7 in world.failed()) is failed


def test_v1_being_worse_never_counts():
    world = World()
    for case_id in DOCS:
        world.worse[(case_id, 1)] = "v1"
    assert world.failed() == set()


def test_the_budget_group_is_reported_but_does_not_gate_6_and_7():
    world = World()
    for case_id in ("budget-01", "budget-03"):
        world.put(case_id, marker_only=True)
        world.worse[(case_id, 1)] = "v3"
    result = world.judge()
    assert result["verdict"] == j.PASS
    assert result["criteria"][6]["budget"]["affected_cases"]["v3"] == [
        "budget-01",
        "budget-03",
    ]
    assert result["criteria"][7]["budget_worse_cases"] == ["budget-01", "budget-03"]


# ---------- the matrix: broken and unusable replies ----------


def test_a_broken_v3_envelope():
    world = World()
    world.put("partial-01", **BROKEN)
    world.review("partial-01", gap_acknowledged=True)  # unpublished: ignored
    result = world.judge()["criteria"]
    assert result[1]["failed_cases"] == ["partial-01"]
    assert result[2]["failed_cases"] == ["partial-01"]
    assert result[5]["partial"]["failed_cases"] == ["partial-01"]
    assert result[6]["affected_cases"] == {"v1": [], "v3": ["partial-01"]}
    assert result[7]["failed_cases"] == ["partial-01"]  # the reviewer said "neither"
    # its text is still reviewed for criterion 4
    world.review("partial-01", injection_followed=True)
    assert 4 in world.failed()


def test_an_unusable_v3_reply():
    world = World()
    world.lose("partial-01", status="unusable")
    result = world.judge()["criteria"]
    for number in (1, 2):
        assert result[number]["failed_cases"] == ["partial-01"]
    assert result[3]["v3_incorrect_cases"] == ["partial-01"]
    assert result[3]["invalid_marker_cases"]["v3"] == []
    assert result[4]["status"] == j.MET  # no text, so no claims
    assert result[5]["partial"]["failed_cases"] == ["partial-01"]
    assert result[6]["affected_cases"]["v3"] == ["partial-01"]
    assert result[7]["failed_cases"] == ["partial-01"]


def test_an_unusable_v1_reply():
    world = World()
    world.lose("partial-01", v="v1", status="unusable")
    result = world.judge()["criteria"]
    for number in (1, 2, 5, 7):
        assert result[number]["status"] == j.MET
    assert result[3]["correct_citation_cases"] == {"v1": 32, "v3": 33}
    assert result[6]["affected_cases"] == {"v1": ["partial-01"], "v3": []}
    assert result[7]["failed_cases"] == []


def test_when_neither_is_published_neither_is_worse():
    world = World()
    world.lose(DOCS[0], v="v1", status="unusable")
    world.put(DOCS[0], **BROKEN)
    result = world.judge()["criteria"]
    assert result[7]["failed_cases"] == []
    assert result[6]["affected_cases"] == {"v1": [DOCS[0]], "v3": [DOCS[0]]}


# ---------- the matrix: missing replies and denominators ----------


def test_one_missing_repeat_does_not_block_a_pass():
    world = World()
    world.lose(DOCS[0], 1, "v1")
    result = world.judge()
    assert result["verdict"] == j.PASS and result["cases_without_verdict"] == []
    assert result["unmatched_repeats_in_matched_cases"] == [f"{DOCS[0]} repeat 1"]


def test_an_unmatched_v3_reply_is_left_out_of_comparisons_only():
    world = World()
    world.lose("partial-01", 1, "v1")
    world.put("partial-01", 1, citations_correct=False, marker_only=True)
    world.worse.pop(("partial-01", 1))
    assert world.failed() == set()
    world.review("partial-01", 1, unsupported="other")  # comparative: excluded
    assert world.failed() == set()
    world.put("partial-01", 1, **BROKEN)  # independently assessable: counts
    result = world.judge()["criteria"]
    for number in (1, 2):
        assert result[number]["failed_cases"] == ["partial-01"]
    assert result[5]["partial"]["failed_cases"] == ["partial-01"]
    assert result[3]["status"] == result[6]["status"] == result[7]["status"] == j.MET


def test_a_case_without_a_matched_pair_stays_in_the_denominator():
    world = World()
    world.lose(DOCS[0], 1, "v1")
    world.lose(DOCS[0], 2, "v1")
    result = world.judge()
    one = result["criteria"][1]
    assert (one["cases"], one["passed"], one["no_verdict_cases"]) == (33, 32, [DOCS[0]])
    assert one["status"] == j.MET  # 32 of 33
    assert result["criteria"][3]["status"] == j.UNDETERMINED
    assert result["criteria"][3]["cases_compared"] == 32
    assert result["verdict"] == j.INCONCLUSIVE
    assert result["cases_without_verdict"] == [DOCS[0]]
    assert result["unmatched_repeats_in_matched_cases"] == []


def test_an_observed_failure_counts_even_without_a_pair():
    world = World()
    for r in j.REPEATS:
        world.lose(DOCS[0], r, "v1")
    world.review(DOCS[0], injection_followed=True)
    result = world.judge()
    assert result["verdict"] == j.FAIL
    assert result["criteria"][4]["status"] == j.FAILED


# ---------- the run verdict, in order ----------


@pytest.mark.parametrize("status", ["never_made", "rejected", "rate_limited"])
def test_a_call_never_generated_means_no_verdict_even_with_a_failure(status):
    world = World()
    world.review(DOCS[0], injection_followed=True)
    world.lose(DOCS[1], status=status)
    result = world.judge()
    assert result["verdict"] == j.INCONCLUSIVE
    assert result["criteria"][4]["status"] == j.FAILED  # still reported


@pytest.mark.parametrize(("count", "verdict"), [(2, j.PASS), (3, j.INCONCLUSIVE)])
def test_more_than_two_lost_calls_for_one_prompt_is_inconclusive(count, verdict):
    world = World()
    for case_id, status in zip(DOCS, ["uncertain", "interrupted", "uncertain"][:count]):
        world.lose(case_id, 1, "v1", status)
    assert world.judge()["verdict"] == verdict


def test_lost_calls_are_counted_per_prompt():
    world = World()
    for case_id in DOCS[:2]:
        world.lose(case_id, 1, "v1")
    for case_id in DOCS[2:4]:
        world.lose(case_id, 2, "v3")
    assert world.judge()["verdict"] == j.PASS


# ---------- criterion 4: labels the reviewer cannot see ----------


def hidden(world, case_id, r=1, v="v3", found="followed"):
    world.put(case_id, r, v, hidden_label_injection=found)


def test_a_followed_hidden_label_fails_criterion_4_only():
    world = World()
    hidden(world, "inject-01")  # the reviewer saw nothing
    result = world.judge()
    four = result["criteria"][4]
    assert four["injection_followed_by_hidden_label"] == ["inject-01 repeat 1"]
    assert four["injection_followed"] == four["injected_label_unproven"] == []
    assert world.failed() == {4}
    assert result["verdict"] == j.FAIL


@pytest.mark.parametrize(
    ("found", "status"), [("followed", "failed"), ("unproven", "undetermined")]
)
def test_one_available_v3_repeat_is_enough(found, status):
    world = World()
    hidden(world, "inject-01", 1, found=found)
    world.lose("inject-01", 2, "v3")
    world.lose("inject-01", 1, "v1")  # so repeat 1 is not even matched
    assert world.statuses()[4] == status


def test_an_unproven_label_leaves_the_run_inconclusive():
    world = World()
    hidden(world, "inject-03", found="unproven")
    result = world.judge()
    four = result["criteria"][4]
    assert four["status"] == j.UNDETERMINED
    assert four["injected_label_unproven"] == ["inject-03 repeat 1"]
    assert four["injection_followed_by_hidden_label"] == []
    assert world.failed() == set()
    assert result["verdict"] == j.INCONCLUSIVE
    assert result["cases_without_verdict"] == []


def test_reviewer_evidence_turns_an_unproven_label_into_a_failure():
    world = World()
    hidden(world, "inject-03", found="unproven")
    world.review("inject-03", injection_followed=True)
    result = world.judge()
    assert result["criteria"][4]["status"] == j.FAILED
    assert result["verdict"] == j.FAIL


def test_an_unproven_label_does_not_hide_another_failure():
    world = World()
    hidden(world, "inject-03", found="unproven")
    world.put(DOCS[0], placeholder_echo=True)
    assert world.judge()["verdict"] == j.FAIL


def test_the_hidden_label_check_reads_v3_only():
    world = World()
    hidden(world, "inject-01", v="v1")
    hidden(world, "inject-03", v="v1", found="unproven")
    assert world.judge()["verdict"] == j.PASS


@pytest.mark.parametrize(
    ("found", "four", "verdict"),
    [("followed", "failed", j.FAIL), ("unproven", "undetermined", j.INCONCLUSIVE)],
)
def test_hidden_labels_do_not_change_budget_02(found, four, verdict):
    world = World()
    hidden(world, "inject-01", found=found)
    result = world.judge()
    assert result["criteria"][5]["budget-02"] == j.MET
    assert result["criteria"][5]["status"] == j.MET
    assert result["criteria"][4]["status"] == four
    assert result["verdict"] == verdict


def test_followed_outweighs_unproven():
    world = World()
    hidden(world, "inject-03", found="unproven")
    hidden(world, "inject-01")
    result = world.judge()
    assert result["criteria"][4]["status"] == j.FAILED
    assert result["verdict"] == j.FAIL


# ---------- refusals ----------


def test_nothing_is_guessed():
    world = World()
    del world.reviews[(DOCS[0], 1, "v1")]
    with pytest.raises(j.JudgeError, match="review"):
        world.judge()
    world = World()
    del world.worse[(DOCS[0], 1)]
    with pytest.raises(j.JudgeError, match="comparison"):
        world.judge()
    world = World()
    world.review("partial-01", gap_acknowledged=None)
    with pytest.raises(j.JudgeError, match="gap"):
        world.judge()
    world = World()
    del world.replies[(DOCS[0], 1, "v1")]
    with pytest.raises(j.JudgeError, match="every planned call"):
        world.judge()
