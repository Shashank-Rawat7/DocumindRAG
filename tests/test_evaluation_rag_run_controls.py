"""C11 execution safety controls: run token budget, inter-question pacing, circuit breaker (offline).

Real journals and the real capture wrapper with fake providers; the driver loop is exercised with its database steps
replaced (``_execute`` / ``_build_record``), so no database, provider or dataset file is touched. Run focused:
    pytest tests/test_evaluation_rag_run_controls.py --noconftest
"""
import json
from types import SimpleNamespace

import pytest
from pydantic import SecretStr

from app.core.chat_config import (
    LEASE_SECONDS,
    MAX_COMPLETION_TOKENS,
    MAX_REQUEST_RESERVATION,
    PROVIDER_TIMEOUT_SECONDS,
    ChatSettings,
)
from app.rag.chat_prompt import estimate_prompt_tokens
from app.rag.chat_provider import (
    ProviderResultKind,
    ProviderUsage,
    SettlementAction,
    completed,
    rate_limited,
    rejected,
    settlement_action,
    uncertain,
    unusable,
)
from app.rag.evaluation import rag_abstention as a
from app.rag.evaluation import rag_capture as cap
from app.rag.evaluation import rag_driver as d
from app.rag.evaluation import rag_report as r
from app.rag.evaluation import rag_run_controls as c
from app.rag.evaluation import rag_run_prep as p
from tests.test_evaluation_rag_run_prep import FakeSessions

SETTINGS = ChatSettings(groq_api_key=SecretStr("not-a-real-key"), daily_token_limit=10_000_000, model="m")
SYSTEM, USER = "s", "u"
RESERVED = estimate_prompt_tokens(SYSTEM, USER) + MAX_COMPLETION_TOKENS  # what every call below reserves
H64 = "a" * 64
IDENT = p.collect_runtime_identity()
GATE = p.collect_gate_files_sha256()


def usage(total):
    completion = min(10, total)
    return ProviderUsage(total - completion, completion)


class Inner:
    def __init__(self, results):
        self.results = list(results)
        self.calls = 0

    def generate(self, system, user):
        self.calls += 1
        item = self.results.pop(0)
        if isinstance(item, BaseException):
            raise item
        return item


class Rig:
    """A real journal and capture wrapper in a temp directory (a restart is a new Rig on the same directory)."""

    def __init__(self, tmp_path, results=(), budget=None, call_cap=48):
        self.dir = tmp_path / "evidence"
        self.evidence = cap.EvidenceFiles(self.dir)
        self.journal = cap.JournalWriter(self.evidence.journal_path, "run")
        self.inner = Inner(results)
        self.gate = None if budget is None else c.RunTokenBudget(budget)
        self.wrapper = cap.CapturingProvider(self.inner, self.journal, self.evidence, call_cap=call_cap,
                                             budget_gate=self.gate)
        if not self.journal.state.events:
            self.journal.append("run_started", question_count=9)

    @property
    def state(self):
        return self.journal.state

    def question(self, qid, n_calls):
        self.journal.append("question_started", question_id=qid, request_id=1, idempotency_key="k", input_sha256=H64)
        self.wrapper.begin_question(qid)
        for _ in range(n_calls):
            self.wrapper.generate(SYSTEM, USER)
        self.wrapper.end_question()
        self.journal.append("question_finished", question_id=qid, retry_sleep_ms=0,
                            outcome={"pipeline_outcome": "answered"})


def budget_state(rig):
    return c.compute_budget_state(rig.state)


# ---- charges ---------------------------------------------------------------------------------------------------
@pytest.mark.parametrize("result,expected", [
    (completed("x", usage(1500)), 1500),
    (completed("x", usage(9000)), 9000),  # above any reservation: nothing clamps it
    (completed("x"), RESERVED),  # no usage reported: the reservation
    (unusable(usage(700)), 700),
    (unusable(), RESERVED),
    (rate_limited(1000), 0),
    (rejected(), 0),
    (uncertain(), RESERVED),
])
def test_journal_charges_match_the_settlement_rules(tmp_path, result, expected):
    rig = Rig(tmp_path, [result], budget=10 * MAX_REQUEST_RESERVATION)
    rig.question("q1", 1)
    assert budget_state(rig).settled == expected


@pytest.mark.parametrize("result", [completed("x", usage(5)), completed("x"), unusable(usage(5)), unusable(),
                                    rate_limited(10), rejected(), uncertain()])
def test_charge_function_agrees_with_the_pipeline_settlement_action(result):
    action = settlement_action(result)
    u = result.usage
    charge = c.settled_charge(result.kind.value, None if u is None else u.prompt_tokens,
                              None if u is None else u.completion_tokens, RESERVED)
    if action in (SettlementAction.MARK_RATE_LIMITED, SettlementAction.MARK_REJECTED):
        assert charge == 0
    elif action is SettlementAction.MARK_UNCERTAIN:
        assert charge == RESERVED
    else:  # PUBLISH / FAIL_WITH_USAGE: actual usage, or the reservation when none was reported
        assert charge == (RESERVED if u is None else u.total_tokens)


def test_an_exception_inside_the_call_is_charged_the_reservation(tmp_path):
    rig = Rig(tmp_path, [RuntimeError("boom")], budget=10 * MAX_REQUEST_RESERVATION)
    rig.journal.append("question_started", question_id="q1", request_id=1, idempotency_key="k", input_sha256=H64)
    rig.wrapper.begin_question("q1")
    with pytest.raises(RuntimeError):
        rig.wrapper.generate(SYSTEM, USER)
    assert budget_state(rig).settled == RESERVED


def test_the_reservation_is_the_pipelines_and_is_journaled(tmp_path):
    rig = Rig(tmp_path, [completed("x", usage(100))], budget=10 * MAX_REQUEST_RESERVATION)
    assert rig.gate.reserve_for(SYSTEM, USER) == RESERVED
    rig.question("q1", 1)
    assert rig.state.questions["q1"].invocations[1].reserved_tokens == RESERVED


def test_retry_after_a_rate_limit_is_charged_once_by_its_usage(tmp_path):
    rig = Rig(tmp_path, [rate_limited(1000), completed("x", usage(1200))], budget=10 * MAX_REQUEST_RESERVATION)
    rig.question("q1", 2)
    assert budget_state(rig).settled == 1200 and rig.state.calls_started == 2


# ---- admission and refusal ---------------------------------------------------------------------------------------
def test_a_call_that_does_not_fit_is_refused_without_calling_the_provider(tmp_path):
    rig = Rig(tmp_path, [completed("x", usage(MAX_REQUEST_RESERVATION - 100)), completed("never", usage(1))],
              budget=MAX_REQUEST_RESERVATION)
    rig.question("q1", 1)
    rig.journal.append("question_started", question_id="q2", request_id=2, idempotency_key="k2", input_sha256=H64)
    rig.wrapper.begin_question("q2")
    result = rig.wrapper.generate(SYSTEM, USER)
    assert result.kind is ProviderResultKind.REJECTED and rig.inner.calls == 1
    inv = rig.state.questions["q2"].invocations[1]
    assert (inv.kind, inv.refusal_reason) == ("refusal", "run_budget")
    assert rig.state.calls_started == 1 and rig.state.refused == 1
    assert budget_state(rig).spent == MAX_REQUEST_RESERVATION - 100  # a refusal charges nothing


def test_the_boundary_is_inclusive(tmp_path):
    budget = MAX_REQUEST_RESERVATION
    rig = Rig(tmp_path, [completed("x", usage(budget - RESERVED)), completed("y", usage(1)),
                         completed("z", usage(budget - RESERVED + 1)), completed("w", usage(1))], budget=budget)
    rig.question("q1", 1)
    assert rig.gate.admits(rig.state, RESERVED)  # spent + reservation == budget exactly
    assert not rig.gate.admits(rig.state, RESERVED + 1)


def test_usage_above_the_reservation_reduces_the_remaining_budget(tmp_path):
    rig = Rig(tmp_path, [completed("x", usage(4000))], budget=MAX_REQUEST_RESERVATION)
    rig.question("q1", 1)
    assert rig.gate.remaining(rig.state) == MAX_REQUEST_RESERVATION - 4000
    assert not rig.gate.admits(rig.state, RESERVED)  # 4000 + ~1050 > 4524


def test_question_admission_needs_only_the_first_call_at_the_worst_case(tmp_path):
    rig = Rig(tmp_path, [completed("x", usage(1))], budget=2 * MAX_REQUEST_RESERVATION)
    assert rig.wrapper.admission_refusal("q1") is None
    rig.question("q1", 1)
    # one worst-case call fits; two (a hypothetical retry) are not required
    assert rig.gate.admits_question(rig.state, 1) and rig.gate.admits_question(rig.state, 2)
    assert rig.wrapper.admission_refusal("q2") is None


def test_question_admission_boundary_is_one_maximum_reservation(tmp_path):
    rig = Rig(tmp_path, [completed("x", usage(MAX_REQUEST_RESERVATION - 1))], budget=2 * MAX_REQUEST_RESERVATION - 1)
    rig.question("q1", 1)
    assert rig.wrapper.admission_refusal("q2") is None  # spent + 4,524 == budget
    rig2 = Rig(tmp_path / "b", [completed("x", usage(MAX_REQUEST_RESERVATION))], budget=2 * MAX_REQUEST_RESERVATION - 1)
    rig2.question("q1", 1)
    assert rig2.wrapper.admission_refusal("q2") == "budget"


def test_a_retry_is_gated_by_the_call_level_check_not_reserved_in_advance(tmp_path):
    budget = 2 * MAX_REQUEST_RESERVATION - 1  # q1 is admitted; after a rate limit the retry still fits only if room remains
    rig = Rig(tmp_path, [rate_limited(1000), completed("never", usage(1))], budget=budget)
    rig.journal.append("question_started", question_id="q1", request_id=1, idempotency_key="k", input_sha256=H64)
    assert rig.wrapper.admission_refusal("q1") is None
    rig.wrapper.begin_question("q1")
    rig.wrapper.generate(SYSTEM, USER)  # rate limited: settles at zero
    assert budget_state(rig).spent == 0
    retry = rig.wrapper.generate(SYSTEM, USER)  # admitted by the call-level gate: 0 + reservation <= budget
    assert retry.kind is ProviderResultKind.COMPLETED and rig.inner.calls == 2


def test_a_retry_that_no_longer_fits_is_refused_by_the_call_gate_and_charges_nothing(tmp_path):
    rig = Rig(tmp_path, [unusable(usage(4000)), completed("never", usage(1))], budget=MAX_REQUEST_RESERVATION)
    rig.journal.append("question_started", question_id="q1", request_id=1, idempotency_key="k", input_sha256=H64)
    assert rig.wrapper.admission_refusal("q1") is None  # admitted on its first call alone
    rig.wrapper.begin_question("q1")
    rig.wrapper.generate(SYSTEM, USER)  # unusable with 4,000 tokens of usage: charged by usage
    retry = rig.wrapper.generate(SYSTEM, USER)
    assert retry.kind is ProviderResultKind.REJECTED and rig.inner.calls == 1
    assert rig.state.questions["q1"].invocations[2].refusal_reason == "run_budget"
    assert budget_state(rig).spent == 4000


def test_a_36_question_run_at_maximum_reservations_is_not_refused_because_retries_are_possible(tmp_path):
    # every initial call settles at the maximum reservation (4,524 tokens of usage)
    budget = c.C11_RUN_TOKEN_BUDGET
    rig = Rig(tmp_path, [completed("x", usage(MAX_REQUEST_RESERVATION)) for _ in range(36)], budget=budget)
    for number in range(1, 37):
        assert rig.wrapper.admission_refusal(f"q{number}") is None, number
        rig.question(f"q{number}", 1)
    assert budget_state(rig).spent == 36 * MAX_REQUEST_RESERVATION < budget
    assert rig.state.calls_started == 36 and rig.state.refused == 0


def test_the_36_question_run_is_not_stopped_by_the_driver_either(tmp_path):
    script = {f"q{i}": [completed("x", usage(MAX_REQUEST_RESERVATION))] for i in range(1, 37)}
    result = make_driver(tmp_path, script, sleeps=[]).run(items(script))
    assert result.stop_reason == "completed" and not result.not_run and result.tokens_spent == 36 * MAX_REQUEST_RESERVATION


def test_the_call_cap_still_applies_and_wins_over_the_budget(tmp_path):
    rig = Rig(tmp_path, [completed("x", usage(MAX_REQUEST_RESERVATION))], budget=MAX_REQUEST_RESERVATION, call_cap=1)
    rig.question("q1", 1)
    assert rig.wrapper.admission_refusal("q2") == "capacity"
    rig.journal.append("question_started", question_id="q2", request_id=2, idempotency_key="k2", input_sha256=H64)
    rig.wrapper.begin_question("q2")
    rig.wrapper.generate(SYSTEM, USER)
    assert rig.state.questions["q2"].invocations[1].refusal_reason == "run_cap"


def test_without_a_gate_nothing_changes(tmp_path):
    rig = Rig(tmp_path, [completed("x", usage(10_000_000))])
    rig.question("q1", 1)
    assert rig.wrapper.admission_refusal("q2") is None
    assert rig.state.questions["q1"].invocations[1].reserved_tokens is None


def test_budget_must_hold_one_maximum_reservation():
    with pytest.raises(ValueError):
        c.RunTokenBudget(MAX_REQUEST_RESERVATION - 1)
    with pytest.raises(ValueError):
        c.RunTokenBudget(True)


# ---- dangling, uncertain, replay and resume ------------------------------------------------------------------------
def start_call_without_finishing(rig, qid, reserved=1500):
    rig.journal.append("question_started", question_id=qid, request_id=1, idempotency_key="k", input_sha256=H64)
    rig.journal.append("invocation", question_id=qid, invocation_index=1)
    rig.journal.append("call_started", question_id=qid, invocation_index=1, call_index=1, system_sha256=H64,
                       user_sha256=H64, reserved_tokens=reserved)


def test_a_call_in_flight_is_an_active_reservation_then_a_dangling_one_after_a_crash(tmp_path):
    rig = Rig(tmp_path, budget=10 * MAX_REQUEST_RESERVATION)
    start_call_without_finishing(rig, "q1")
    live = budget_state(rig)
    assert (live.active_reserved, live.dangling_reserved, live.spent) == (1500, 0, 1500)
    rig.journal.close()
    resumed = Rig(tmp_path, budget=10 * MAX_REQUEST_RESERVATION)  # the process restarted: same journal
    resumed.journal.append("question_resumed", question_id="q1")
    after = budget_state(resumed)
    assert (after.active_reserved, after.dangling_reserved, after.spent) == (0, 1500, 1500)  # never released


def test_a_dangling_call_counts_against_admission_after_resume(tmp_path):
    rig = Rig(tmp_path, budget=MAX_REQUEST_RESERVATION)
    start_call_without_finishing(rig, "q1", reserved=MAX_REQUEST_RESERVATION - 100)
    rig.journal.close()
    resumed = Rig(tmp_path, budget=MAX_REQUEST_RESERVATION)
    assert not resumed.gate.admits(resumed.state, RESERVED)


def test_a_journal_from_before_the_gate_is_charged_the_worst_case_per_call(tmp_path):
    rig = Rig(tmp_path, [completed("x")])  # no gate: reserved_tokens is not journaled
    rig.question("q1", 1)
    state = budget_state(rig)
    assert state.calls_without_reservation == 1 and state.settled == MAX_REQUEST_RESERVATION


def test_replay_rebuilds_the_same_budget_and_streak(tmp_path):
    results = [completed("x", usage(2500)), rate_limited(1000), completed("y", usage(9000)), uncertain(), unusable()]
    rig = Rig(tmp_path, results, budget=100 * MAX_REQUEST_RESERVATION)
    rig.question("q1", 1)
    rig.question("q2", 2)
    rig.question("q3", 1)
    rig.question("q4", 1)
    live = (budget_state(rig), c.consecutive_final_failures(rig.state))
    replayed = cap.replay_journal(rig.evidence.journal_path)
    assert (c.compute_budget_state(replayed), c.consecutive_final_failures(replayed)) == live
    assert live[1] == 2 and live[0].settled == 2500 + 9000 + 2 * RESERVED


@pytest.mark.parametrize("value", [True, -1, 1.5, "7"])
def test_a_malformed_reservation_is_refused_by_the_reducer(tmp_path, value):
    rig = Rig(tmp_path)
    rig.journal.append("question_started", question_id="q1", request_id=1, idempotency_key="k", input_sha256=H64)
    rig.journal.append("invocation", question_id="q1", invocation_index=1)
    with pytest.raises(cap.EvidenceError):
        rig.journal.append("call_started", question_id="q1", invocation_index=1, call_index=1, system_sha256=H64,
                           user_sha256=H64, reserved_tokens=value)


# ---- circuit breaker (streak from the journal) ---------------------------------------------------------------------
def streak(tmp_path, results_per_question):
    flat = [item for question in results_per_question for item in question]
    rig = Rig(tmp_path, flat, budget=100 * MAX_REQUEST_RESERVATION)
    for number, question in enumerate(results_per_question, 1):
        rig.question(f"q{number}", len(question))
    return c.consecutive_final_failures(rig.state)


OK, FAIL, RL_OK, RL_RL = ([completed("x", usage(100))], [uncertain()],
                          [rate_limited(1000), completed("x", usage(100))], [rate_limited(1000), rate_limited(1000)])


@pytest.mark.parametrize("sequence,expected", [
    ([FAIL, FAIL, FAIL], 3),
    ([FAIL, FAIL, OK], 0),  # a success resets the streak
    ([FAIL, OK, FAIL, FAIL], 2),
    ([FAIL, FAIL, RL_OK], 0),  # a rate limit followed by a successful retry is not a final failure
    ([FAIL, RL_OK, FAIL], 1),
    ([RL_RL, RL_RL], 2),  # a rate limit that stays a rate limit is final
    ([[unusable()], [rejected()], [uncertain()]], 3),
])
def test_failure_streak(tmp_path, sequence, expected):
    assert streak(tmp_path, sequence) == expected


def test_a_question_without_a_provider_call_changes_nothing(tmp_path):
    rig = Rig(tmp_path, [uncertain(), uncertain()], budget=100 * MAX_REQUEST_RESERVATION)
    rig.question("q1", 1)
    rig.question("q2", 0)  # answered or failed without reaching the provider
    rig.question("q3", 1)
    assert c.consecutive_final_failures(rig.state) == 2


def test_the_streak_follows_finishing_order_not_start_order(tmp_path):
    rig = Rig(tmp_path, [uncertain(), completed("x", usage(1)), uncertain()], budget=100 * MAX_REQUEST_RESERVATION)
    rig.journal.append("question_started", question_id="b", request_id=1, idempotency_key="k", input_sha256=H64)
    rig.state.question("a")  # created (e.g. by an admission check) before b finished, but not yet started
    rig.wrapper.begin_question("b")
    rig.wrapper.generate(SYSTEM, USER)
    rig.wrapper.end_question()
    rig.journal.append("question_finished", question_id="b", retry_sleep_ms=0, outcome={"pipeline_outcome": "answered"})
    rig.question("a", 1)
    assert [q for q in sorted((q for q in rig.state.questions.values() if q.finished),
                              key=lambda q: q.finished_at_seq)] == [rig.state.questions["b"], rig.state.questions["a"]]


# ---- the driver loop: pacing, breaker, budget, cap, resume ---------------------------------------------------------
def make_driver(tmp_path, script, *, sleeps, pacing=5.0, threshold=3, budget=c.C11_RUN_TOKEN_BUDGET, call_cap=48,
                executed=None, gate=None, min_interval=0.0):
    """A RunDriver whose database steps are replaced. ``script`` maps question id -> provider results to play."""
    queue = [item for qid in script for item in script[qid]]
    driver = d.RunDriver(
        session_factory=FakeSessions(), owner_id=1, inner_provider=Inner(queue), embedder=object(), settings=SETTINGS,
        evidence_dir=tmp_path / "evidence", run_id="run-1", corpus_keys={}, annotate=a.annotate, sleep=sleeps.append,
        call_cap=call_cap, pacing_seconds=pacing, circuit_breaker_threshold=threshold, token_budget=budget,
        execution_gate=gate, min_call_interval_seconds=min_interval)

    def execute(item, state):
        if executed is not None:
            executed.append(item.question_id)
        if state.started:
            driver.journal.append("question_resumed", question_id=item.question_id)
        else:
            driver.journal.append("question_started", question_id=item.question_id, request_id=1,
                                  idempotency_key="k", input_sha256=d.input_identity(item))
        driver.provider.begin_question(item.question_id)
        for _ in script[item.question_id]:
            driver.provider.generate(SYSTEM, USER)
        driver.provider.end_question()
        driver.journal.append("question_finished", question_id=item.question_id,
                              retry_sleep_ms=state.retry_sleep_ms, outcome={"pipeline_outcome": "answered"})

    driver._execute = execute
    driver._build_record = lambda item: SimpleNamespace(
        question_id=item.question_id, harness_refusal=False, outcome_category=SimpleNamespace(value="o1_published"),
        ledger_status=SimpleNamespace(value="match"))
    return driver


def items(script):
    return [d.EvalQuestion(qid, r.Section.ANSWERABLE, "q", "en") for qid in script]


def stops(driver):
    return [event for event in cap.read_journal(driver.evidence.journal_path)[0] if event["event"] == "run_stopped"]


def test_no_sleep_before_the_first_question_and_five_seconds_between_the_rest(tmp_path):
    script = {"q1": [completed("x", usage(10))], "q2": [completed("x", usage(10))], "q3": [completed("x", usage(10))]}
    sleeps = []
    driver = make_driver(tmp_path, script, sleeps=sleeps)
    result = driver.run(items(script))
    assert result.stop_reason == "completed" and sleeps == [5.0, 5.0]
    names = [e["event"] for e in cap.read_journal(driver.evidence.journal_path)[0]]
    assert "retry_sleep" not in names  # pacing is not a retry sleep, so cumulative retry sleep is untouched


def test_a_single_question_run_never_sleeps(tmp_path):
    script = {"q1": [completed("x", usage(10))]}
    sleeps = []
    make_driver(tmp_path, script, sleeps=sleeps).run(items(script))
    assert sleeps == []


def test_resume_never_sleeps_for_replayed_questions_nor_before_its_first_new_one(tmp_path):
    script = {f"q{i}": [completed("x", usage(10))] for i in range(1, 4)}
    first, executed = [], []
    driver = make_driver(tmp_path, script, sleeps=first, executed=executed)
    assert driver.run(items(script), should_stop=lambda: len(executed) >= 1).stop_reason == "operator_stop"
    assert first == [] and executed == ["q1"]
    driver.close()
    second, executed2 = [], []
    resumed = make_driver(tmp_path, {k: v for k, v in script.items() if k != "q1"}, sleeps=second, executed=executed2)
    resumed._build_record = driver._build_record
    resumed.provider._inner.results = [completed("x", usage(10)), completed("x", usage(10))]
    result = resumed.run(items(script))
    assert result.stop_reason == "completed" and executed2 == ["q2", "q3"] and second == [5.0]


def test_pacing_is_off_by_default_in_the_driver_and_set_by_the_factory(tmp_path):
    script = {"q1": [completed("x", usage(10))], "q2": [completed("x", usage(10))]}
    sleeps = []
    make_driver(tmp_path, script, sleeps=sleeps, pacing=0.0, threshold=None, budget=None).run(items(script))
    assert sleeps == []
    assert (c.PACING_SECONDS, c.CIRCUIT_BREAKER_THRESHOLD, c.C11_RUN_TOKEN_BUDGET) == (5.0, 3, 217_152)


def test_the_call_interval_is_14_seconds_and_leaves_room_inside_the_attempt_lease():
    assert c.MIN_CALL_INTERVAL_SECONDS == 14.0
    # the wait happens while the pipeline's attempt is running: the interval plus the provider timeout must fit the lease
    assert c.MIN_CALL_INTERVAL_SECONDS + PROVIDER_TIMEOUT_SECONDS < LEASE_SECONDS


def test_the_driver_gives_its_sleep_and_the_interval_to_the_provider_wrapper(tmp_path):
    script = {"q1": [completed("x", usage(10))], "q2": [completed("x", usage(10))]}
    sleeps = []
    make_driver(tmp_path, script, sleeps=sleeps, pacing=0.0, min_interval=14.0).run(items(script))
    assert len(sleeps) == 1 and 13.5 < sleeps[0] <= 14.0  # only the second call waits; the first has no predecessor


def test_the_call_interval_adds_to_the_question_pacing_and_does_not_replace_it(tmp_path):
    script = {"q1": [completed("x", usage(10))], "q2": [completed("x", usage(10))]}
    sleeps = []
    make_driver(tmp_path, script, sleeps=sleeps, pacing=5.0, min_interval=14.0).run(items(script))
    assert len(sleeps) == 2 and sleeps[0] == 5.0 and 13.5 < sleeps[1] <= 14.0  # the fake sleep does not advance real time


def test_three_consecutive_final_failures_stop_the_run_and_the_stop_is_journaled(tmp_path):
    script = {"q1": [uncertain()], "q2": [uncertain()], "q3": [uncertain()], "q4": [completed("x", usage(10))]}
    sleeps, executed = [], []
    driver = make_driver(tmp_path, script, sleeps=sleeps, executed=executed)
    result = driver.run(items(script))
    assert result.stop_reason == "circuit_breaker" and result.not_run == ("q4",) and executed == ["q1", "q2", "q3"]
    assert result.consecutive_final_failures == 3 and len(result.questions) == 3
    (stop,) = stops(driver)
    assert (stop["reason"], stop["consecutive_final_failures"], stop["not_run"]) == ("circuit_breaker", 3, 1)


def test_a_success_or_a_recovered_rate_limit_resets_the_streak(tmp_path):
    script = {"q1": [uncertain()], "q2": [uncertain()], "q3": [rate_limited(1000), completed("x", usage(10))],
              "q4": [uncertain()], "q5": [uncertain()], "q6": [completed("x", usage(10))]}
    driver = make_driver(tmp_path, script, sleeps=[])
    result = driver.run(items(script))
    assert result.stop_reason == "completed" and result.consecutive_final_failures == 0 and not result.not_run


def test_resume_after_a_breaker_stop_reconstructs_the_streak_and_stops_again(tmp_path):
    script = {"q1": [uncertain()], "q2": [uncertain()], "q3": [uncertain()], "q4": [completed("x", usage(10))]}
    driver = make_driver(tmp_path, script, sleeps=[])
    driver.run(items(script))
    driver.close()
    executed = []
    resumed = make_driver(tmp_path, {"q4": script["q4"]}, sleeps=[], executed=executed)
    result = resumed.run(items(script))
    assert result.stop_reason == "circuit_breaker" and executed == [] and result.consecutive_final_failures == 3


def test_the_breaker_can_be_off(tmp_path):
    script = {f"q{i}": [uncertain()] for i in range(1, 5)}
    result = make_driver(tmp_path, script, sleeps=[], threshold=None).run(items(script))
    assert result.stop_reason == "completed" and result.consecutive_final_failures == 4


def test_the_budget_stops_the_run_before_a_question_that_cannot_fit(tmp_path):
    script = {"q1": [completed("x", usage(MAX_REQUEST_RESERVATION))], "q2": [completed("x", usage(10))]}
    executed = []
    driver = make_driver(tmp_path, script, sleeps=[], budget=2 * MAX_REQUEST_RESERVATION - 1, executed=executed)  # q1's usage leaves less than one maximum reservation
    result = driver.run(items(script))
    assert result.stop_reason == "budget" and executed == ["q1"] and result.not_run == ("q2",)
    assert result.tokens_spent == MAX_REQUEST_RESERVATION and result.early_stop
    (stop,) = stops(driver)
    assert (stop["reason"], stop["tokens_spent"]) == ("budget", MAX_REQUEST_RESERVATION)


def test_usage_above_the_reservation_can_close_the_budget_early(tmp_path):
    script = {"q1": [completed("x", usage(2 * MAX_REQUEST_RESERVATION))], "q2": [completed("x", usage(10))]}
    result = make_driver(tmp_path, script, sleeps=[], budget=3 * MAX_REQUEST_RESERVATION - 1).run(items(script))
    assert result.stop_reason == "budget" and result.not_run == ("q2",)


def test_the_call_cap_still_stops_the_run_with_its_own_reason(tmp_path):
    script = {"q1": [completed("x", usage(10))], "q2": [completed("x", usage(10))]}
    result = make_driver(tmp_path, script, sleeps=[], call_cap=2).run(items(script))
    assert result.stop_reason == "capacity" and result.not_run == ("q2",)  # 1 call left: a retry could not fit


def test_when_both_the_cap_and_the_budget_are_exhausted_the_cap_is_reported(tmp_path):
    script = {"q1": [completed("x", usage(MAX_REQUEST_RESERVATION))], "q2": [completed("x", usage(10))]}
    result = make_driver(tmp_path, script, sleeps=[], call_cap=2, budget=2 * MAX_REQUEST_RESERVATION - 1).run(items(script))
    assert result.stop_reason == "capacity"  # q2 fails both checks; the cap is checked first


def test_the_breaker_is_checked_before_capacity_and_budget(tmp_path):
    script = {f"q{i}": [uncertain()] for i in range(1, 5)}
    result = make_driver(tmp_path, script, sleeps=[], call_cap=4).run(items(script))  # 3 calls used: q4 would also lack capacity
    assert result.stop_reason == "circuit_breaker"


@pytest.mark.parametrize("bad", [{"pacing_seconds": -1}, {"pacing_seconds": True}, {"pacing_seconds": float("nan")},
                                 {"circuit_breaker_threshold": 0}, {"circuit_breaker_threshold": True},
                                 {"token_budget": 100}, {"min_call_interval_seconds": -1},
                                 {"min_call_interval_seconds": True}, {"min_call_interval_seconds": float("nan")},
                                 {"min_call_interval_seconds": float("inf")}])
def test_driver_arguments_are_validated(tmp_path, bad):
    with pytest.raises(ValueError):
        d.RunDriver(session_factory=FakeSessions(), owner_id=1, inner_provider=Inner([]), embedder=object(),
                    settings=SETTINGS, evidence_dir=tmp_path / "e", run_id="r", corpus_keys={}, annotate=a.annotate,
                    **bad)


# ---- the factory applies the approved controls and refuses to change them ----------------------------------------
def factory_arguments(tmp_path, **over):
    base = {"session_factory": FakeSessions(), "owner_id": 1, "inner_provider": Inner([]), "embedder": object(),
            "settings": SETTINGS, "evidence_dir": tmp_path / "evidence", "run_id": "run-1", "corpus_keys": {}}
    base.update(over)
    return base


def test_the_factory_applies_the_approved_controls(tmp_path):
    driver = p.build_run_driver(preflight_identity=IDENT, preflight_gate_files_sha256=GATE, **factory_arguments(tmp_path))
    try:
        assert driver._pacing_seconds == 5.0 and driver._breaker_threshold == 3
        assert driver.provider._min_interval == 14.0 == p.MIN_CALL_INTERVAL_SECONDS
        assert driver.provider._gate.budget == 217_152 == p.C11_RUN_TOKEN_BUDGET
        assert driver.provider.call_cap == 48
    finally:
        driver.close()


@pytest.mark.parametrize("name,value", [("pacing_seconds", 1.0), ("circuit_breaker_threshold", 5),
                                        ("token_budget", 1_000_000), ("min_call_interval_seconds", 1.0)])
def test_the_factory_refuses_changed_controls(tmp_path, name, value):
    with pytest.raises(p.RunPrepError) as exc:
        p.build_run_driver(preflight_identity=IDENT, preflight_gate_files_sha256=GATE, **factory_arguments(tmp_path, **{name: value}))
    assert exc.value.code == "CONTROLS_FIXED"


def test_budget_constant_is_cap_times_max_reservation():
    assert c.C11_RUN_TOKEN_BUDGET == cap.PROVIDER_CALL_CAP * MAX_REQUEST_RESERVATION == 217_152


def test_the_report_knows_the_budget_refusal_reason():
    assert r.RefusalReason("run_budget") is r.RefusalReason.RUN_BUDGET


# ---- review corrections: breaker only counts final provider failures; harness refusals never do -----------------
def refused_question(rig, qid):
    """A question whose calls are all refused by the harness (never reached the provider)."""
    rig.question(qid, 1)


def test_budget_refusal_of_a_question_is_not_a_provider_failure(tmp_path):
    rig = Rig(tmp_path, [unusable(usage(MAX_REQUEST_RESERVATION)), uncertain()], budget=MAX_REQUEST_RESERVATION)
    rig.question("q1", 1)  # unusable: one real failure, and the budget is now spent
    refused_question(rig, "q2")  # run_budget refusal, provider not called
    assert rig.state.questions["q2"].invocations[1].refusal_reason == "run_budget" and rig.inner.calls == 1
    assert c.consecutive_final_failures(rig.state) == 1  # the refusal neither counts nor resets


def test_run_cap_refusal_is_not_a_provider_failure(tmp_path):
    rig = Rig(tmp_path, [uncertain()], call_cap=1)
    rig.question("q1", 1)
    refused_question(rig, "q2")
    assert rig.state.questions["q2"].invocations[1].refusal_reason == "run_cap"
    assert c.consecutive_final_failures(rig.state) == 1


def test_a_refusal_does_not_reset_the_streak_either(tmp_path):
    rig = Rig(tmp_path, [uncertain(), uncertain(), uncertain()], budget=100 * MAX_REQUEST_RESERVATION, call_cap=3)
    for number in (1, 2, 3):
        rig.question(f"q{number}", 1)
    refused_question(rig, "q4")  # run_cap
    assert c.consecutive_final_failures(rig.state) == 3


def test_a_rate_limit_whose_retry_is_refused_stays_a_provider_failure(tmp_path):
    # the question never obtained a provider answer: its final provider result is the rate limit, not the refusal
    rig = Rig(tmp_path, [rate_limited(1000)], call_cap=1)
    rig.question("q1", 2)
    assert rig.state.questions["q1"].invocations[2].refusal_reason == "run_cap"
    assert c.consecutive_final_failures(rig.state) == 1


def test_rate_limit_then_success_leaves_an_earlier_streak_reset(tmp_path):
    assert streak(tmp_path, [FAIL, FAIL, RL_OK]) == 0
    assert streak(tmp_path / "b", [FAIL, FAIL, RL_RL]) == 3  # the same intermediate attempt, a failing outcome


def test_operator_stop_never_counts_and_leaves_the_streak(tmp_path):
    script = {"q1": [uncertain()], "q2": [uncertain()], "q3": [completed("x", usage(10))]}
    driver = make_driver(tmp_path, script, sleeps=[])
    result = driver.run(items(script), should_stop=lambda: len(driver.journal.state.questions) >= 2
                        and driver.journal.state.questions["q2"].finished)
    assert result.stop_reason == "operator_stop" and result.consecutive_final_failures == 2 and result.early_stop


# ---- pacing across resume ------------------------------------------------------------------------------------------
def test_pacing_after_resume_separates_newly_executed_questions_only(tmp_path):
    script = {f"q{i}": [completed("x", usage(10))] for i in range(1, 6)}
    executed = []
    driver = make_driver(tmp_path, script, sleeps=[], executed=executed)
    driver.run(items(script), should_stop=lambda: len(executed) >= 2)  # q1, q2 run; q3 is not started
    driver.close()
    sleeps, executed2 = [], []
    resumed = make_driver(tmp_path, {k: script[k] for k in ("q3", "q4", "q5")}, sleeps=sleeps, executed=executed2)
    resumed._build_record = driver._build_record
    resumed.provider._inner.results = [completed("x", usage(10)) for _ in range(3)]
    result = resumed.run(items(script))
    assert result.stop_reason == "completed" and executed2 == ["q3", "q4", "q5"]
    assert sleeps == [5.0, 5.0]  # none for q1/q2 (replayed), none before q3 (first of this process), one each for q4, q5


def test_a_resumed_unfinished_question_is_also_the_first_of_its_process(tmp_path):
    script = {"q1": [completed("x", usage(10))], "q2": [completed("x", usage(10))]}
    driver = make_driver(tmp_path, script, sleeps=[])
    driver.journal.append("run_started", question_count=2)
    driver.journal.append("question_started", question_id="q1", request_id=1, idempotency_key="k",
                          input_sha256=d.input_identity(items(script)[0]))  # interrupted: never finished
    driver.close()
    sleeps = []
    resumed = make_driver(tmp_path, script, sleeps=sleeps)
    result = resumed.run(items(script))
    assert result.stop_reason == "completed" and sleeps == [5.0]  # nothing before q1; one between q1 and q2


# ---- report integration: RunIntegrity.early_stop from the stop reason ----------------------------------------------
@pytest.mark.parametrize("reason,not_run,expected", [
    ("completed", 0, False), ("completed", 1, True), ("budget", 2, True), ("capacity", 1, True),
    ("circuit_breaker", 1, True), ("operator_stop", 3, True), ("harness_anomaly", 0, True), ("unreconciled", 0, True),
])
def test_early_stop_follows_the_stop_reason(reason, not_run, expected):
    assert c.early_stop(reason, not_run) is expected
    result = d.DriverRunResult("run", (), {}, tuple(f"q{i}" for i in range(not_run)), reason)
    assert result.early_stop is expected
    integrity = r.RunIntegrity(early_stop=result.early_stop, duplicate_call_audit_passed=True)
    assert integrity.early_stop is expected


def test_a_driver_result_that_completed_everything_is_not_an_early_stop(tmp_path):
    script = {"q1": [completed("x", usage(10))]}
    assert not make_driver(tmp_path, script, sleeps=[]).run(items(script)).early_stop


# ---- identity gate: refuses provider execution before the first provider call ---------------------------------------
class Gate:
    """Like ``PreflightIdentityGate``: every ``verify()`` call is counted (the import check runs on every call), and a
    failure is permanent. ``fail_from`` makes the n-th call (1-based) and every later one fail."""

    def __init__(self, fail=False, fail_from=None):
        self.fail_from = 1 if fail else fail_from
        self.calls = 0
        self.failed = False

    def verify(self):
        self.calls += 1
        if self.failed or (self.fail_from is not None and self.calls >= self.fail_from):
            self.failed = True
            raise RuntimeError("IDENTITY detail that must never be echoed")


def test_a_failing_gate_stops_the_run_before_any_question_or_provider_call(tmp_path):
    script = {"q1": [completed("x", usage(10))], "q2": [completed("x", usage(10))]}
    executed, sleeps = [], []
    driver = make_driver(tmp_path, script, sleeps=sleeps, executed=executed, gate=Gate(fail=True))
    result = driver.run(items(script))
    assert result.stop_reason == "identity_unverified" == c.STOP_IDENTITY and result.early_stop
    assert executed == [] and sleeps == [] and driver.provider._inner.calls == 0 and result.not_run == ("q1", "q2")
    (stop,) = stops(driver)
    assert stop["reason"] == "identity_unverified" and "detail" not in json.dumps(stop)


def test_the_gate_is_verified_before_every_executed_question_and_every_provider_call(tmp_path):
    script = {f"q{i}": [completed("x", usage(10))] for i in range(1, 4)}
    gate = Gate()
    result = make_driver(tmp_path, script, sleeps=[], gate=gate).run(items(script))
    assert result.stop_reason == "completed" and gate.calls == 9  # (driver + wrapper before and after the wait) x 3 questions, none cached


def test_a_gate_that_fails_after_an_earlier_success_stops_the_run_before_the_next_question(tmp_path):
    script = {f"q{i}": [completed("x", usage(10))] for i in range(1, 4)}
    executed = []
    gate = Gate(fail_from=4)  # q1: driver check, two provider-call checks; q2: the driver's check is the fourth call
    driver = make_driver(tmp_path, script, sleeps=[], executed=executed, gate=gate)
    result = driver.run(items(script))
    assert result.stop_reason == "identity_unverified" and result.early_stop
    assert executed == ["q1"] and driver.provider._inner.calls == 1 and result.not_run == ("q2", "q3")


def test_resuming_a_journal_verifies_again_and_cannot_skip_the_gate(tmp_path):
    script = {"q1": [completed("x", usage(10))], "q2": [completed("x", usage(10))]}
    executed = []
    first = make_driver(tmp_path, script, sleeps=[], executed=executed, gate=Gate())
    assert first.run(items(script), should_stop=lambda: len(executed) >= 1).stop_reason == "operator_stop"
    first.close()
    gate = Gate(fail=True)
    resumed = make_driver(tmp_path, {"q2": script["q2"]}, sleeps=[], executed=[], gate=gate)
    result = resumed.run(items(script))
    assert result.stop_reason == "identity_unverified" and gate.calls == 1 and resumed.provider._inner.calls == 0


def test_a_run_with_nothing_left_to_execute_needs_no_provider_and_so_no_verification(tmp_path):
    script = {"q1": [completed("x", usage(10))]}
    first = make_driver(tmp_path, script, sleeps=[], gate=Gate())
    first.run(items(script))
    first.close()
    gate = Gate(fail=True)
    result = make_driver(tmp_path, script, sleeps=[], gate=gate).run(items(script))
    assert result.stop_reason == "completed" and gate.calls == 0


def test_the_gate_refusal_comes_after_the_cheap_admission_checks_so_the_stop_reason_stays_precise(tmp_path):
    script = {f"q{i}": [uncertain()] for i in range(1, 5)}
    result = make_driver(tmp_path, script, sleeps=[], gate=Gate()).run(items(script))
    assert result.stop_reason == "circuit_breaker"  # unchanged by a passing gate


def test_the_capture_wrapper_refuses_without_the_driver_and_never_reaches_the_provider(tmp_path):
    evidence = cap.EvidenceFiles(tmp_path / "evidence")
    journal = cap.JournalWriter(evidence.journal_path, "run")
    inner = Inner([completed("never", usage(1))])
    gate = Gate(fail=True)
    wrapper = cap.CapturingProvider(inner, journal, evidence, execution_gate=gate)  # any other driver path
    journal.append("run_started", question_count=1)
    journal.append("question_started", question_id="q1", request_id=1, idempotency_key="k", input_sha256=H64)
    wrapper.begin_question("q1")
    with pytest.raises(cap.ExecutionRefused) as exc:
        wrapper.generate(SYSTEM, USER)
    assert inner.calls == 0 and "detail" not in str(exc.value) and exc.value.__cause__ is None
    assert not journal.state.questions["q1"].invocations and journal.state.calls_started == 0
    with pytest.raises(cap.ExecutionRefused):  # and again: the refusal is not a one-off
        wrapper.generate(SYSTEM, USER)
    assert gate.calls == 2 and inner.calls == 0


def test_the_wrapper_with_a_passing_gate_calls_the_provider_normally(tmp_path):
    evidence = cap.EvidenceFiles(tmp_path / "evidence")
    journal = cap.JournalWriter(evidence.journal_path, "run")
    inner = Inner([completed("x", usage(10))])
    wrapper = cap.CapturingProvider(inner, journal, evidence, execution_gate=Gate())
    journal.append("run_started", question_count=1)
    journal.append("question_started", question_id="q1", request_id=1, idempotency_key="k", input_sha256=H64)
    wrapper.begin_question("q1")
    assert wrapper.generate(SYSTEM, USER).kind is ProviderResultKind.COMPLETED and inner.calls == 1


def test_the_factory_driver_cannot_reach_the_provider_when_the_identity_changed(tmp_path, monkeypatch):
    changed = p.PreflightIdentityGate(IDENT, GATE, collect=lambda root: SimpleNamespace(different=True))
    inner = Inner([completed("never", usage(1))])
    driver = p.build_run_driver(preflight_identity=IDENT, preflight_gate_files_sha256=GATE, **factory_arguments(tmp_path, inner_provider=inner))
    try:
        driver._execution_gate = changed
        driver.provider._execution_gate = changed
        result = driver.run([d.EvalQuestion("q1", r.Section.ANSWERABLE, "q", "en")])
        assert result.stop_reason == "identity_unverified" and inner.calls == 0
    finally:
        driver.close()


def test_a_shadowed_runtime_import_stops_the_run_before_any_provider_call_even_on_a_resumed_path(tmp_path):
    shadowed = p.PreflightIdentityGate(IDENT, GATE, collect=lambda root: IDENT,
                                       origin_of=lambda name: str(tmp_path / "site-packages" / "stale.py"))
    inner = Inner([completed("never", usage(1))])
    driver = p.build_run_driver(preflight_identity=IDENT, preflight_gate_files_sha256=GATE,
                                **factory_arguments(tmp_path, inner_provider=inner))
    try:
        driver._execution_gate = shadowed  # the driver's own check ...
        driver.provider._execution_gate = shadowed  # ... and the wrapper's, which any other driver path also reaches
        result = driver.run([d.EvalQuestion("q1", r.Section.ANSWERABLE, "q", "en")])
        assert result.stop_reason == "identity_unverified" and inner.calls == 0
        assert shadowed.findings and {code for code, _ in shadowed.findings} == {"IMPORT_OUTSIDE_REPO"}
        with pytest.raises(cap.ExecutionRefused):  # the wrapper refuses on its own, without the driver
            driver.provider.generate(SYSTEM, USER)
        assert inner.calls == 0
    finally:
        driver.close()


def test_a_changed_gate_file_stops_the_run_before_any_provider_call(tmp_path):
    drifted = p.PreflightIdentityGate(IDENT, GATE, collect=lambda root: IDENT, collect_gate=lambda root: "0" * 64)
    inner = Inner([completed("never", usage(1))])
    driver = p.build_run_driver(preflight_identity=IDENT, preflight_gate_files_sha256=GATE,
                                **factory_arguments(tmp_path, inner_provider=inner))
    try:
        driver._execution_gate = drifted
        driver.provider._execution_gate = drifted
        assert driver.run([d.EvalQuestion("q1", r.Section.ANSWERABLE, "q", "en")]).stop_reason == "identity_unverified"
        assert inner.calls == 0
    finally:
        driver.close()


# ---- the real gate: import origins are rechecked before every underlying provider call -------------------------------
class Switch:
    """An import-origin function whose answer for one module can be changed between provider calls."""

    def __init__(self, victim):
        self.victim = victim
        self.where = None
        self.calls = 0

    def __call__(self, name):
        self.calls += 1
        return self.where if (self.where is not None and name == self.victim) else p.loaded_module_origin(name)


def wrapped_with_real_gate(tmp_path, switch, results):
    gate = p.PreflightIdentityGate(IDENT, GATE, collect=lambda root: IDENT, collect_gate=lambda root: GATE,
                                   origin_of=switch)
    evidence = cap.EvidenceFiles(tmp_path / "evidence")
    journal = cap.JournalWriter(evidence.journal_path, "run")
    inner = Inner(results)
    wrapper = cap.CapturingProvider(inner, journal, evidence, execution_gate=gate)
    journal.append("run_started", question_count=1)
    journal.append("question_started", question_id="q1", request_id=1, idempotency_key="k", input_sha256=H64)
    wrapper.begin_question("q1")
    return gate, wrapper, inner, journal


def test_a_runtime_module_shadowed_after_a_successful_call_refuses_the_next_call(tmp_path):
    victim = r.C11_RUNTIME_MODULES[3]
    switch = Switch(victim)
    gate, wrapper, inner, journal = wrapped_with_real_gate(tmp_path, switch, [completed("one", usage(10)),
                                                                              completed("never", usage(10))])
    assert wrapper.generate(SYSTEM, USER).kind is ProviderResultKind.COMPLETED and inner.calls == 1
    checked = switch.calls
    switch.where = str(tmp_path / "site-packages" / "shadow.py")  # the module is now loaded from somewhere else
    with pytest.raises(cap.ExecutionRefused) as exc:
        wrapper.generate(SYSTEM, USER)
    assert inner.calls == 1 and switch.calls > checked  # the underlying provider was not called again
    assert journal.state.calls_started == 1 and exc.value.__cause__ is None
    assert gate.findings == (("IMPORT_OUTSIDE_REPO", victim),) and str(tmp_path) not in repr(gate.findings)


def test_a_failed_import_check_stays_failed_even_if_the_module_looks_right_again(tmp_path):
    victim = r.C11_RUNTIME_MODULES[3]
    switch = Switch(victim)
    gate, wrapper, inner, _ = wrapped_with_real_gate(tmp_path, switch, [completed("one", usage(10)),
                                                                        completed("never", usage(10))])
    wrapper.generate(SYSTEM, USER)
    switch.where = ""  # unresolved
    with pytest.raises(cap.ExecutionRefused):
        wrapper.generate(SYSTEM, USER)
    switch.where = None  # restored
    seen = switch.calls
    for _ in range(3):
        with pytest.raises(cap.ExecutionRefused):
            wrapper.generate(SYSTEM, USER)
    with pytest.raises(p.RunPrepError) as exc:
        gate.verify()
    assert exc.value.code == "IMPORTS_NOT_VERIFIED" and inner.calls == 1
    assert switch.calls == seen  # a sticky failure does not even look again
