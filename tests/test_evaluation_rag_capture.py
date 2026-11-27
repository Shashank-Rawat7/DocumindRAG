"""C11.2: the journal and the provider capture wrapper (no database, no network, a scripted provider)."""
from __future__ import annotations

import json

import pytest

from app.rag.chat_provider import (
    ProviderResultKind,
    ProviderUsage,
    completed,
    rate_limited,
    rejected,
    uncertain,
    unusable,
)
from app.rag.evaluation.rag_capture import (
    PROVIDER_CALL_CAP,
    CapturingProvider,
    EvidenceError,
    ExecutionRefused,
    EvidenceFiles,
    JournalWriter,
    read_journal,
    replay_journal,
    sha256_text,
)
from app.core.chat_config import MAX_REQUEST_RESERVATION
from app.rag.evaluation.rag_run_controls import RunTokenBudget, compute_budget_state
from tests.chat_fakes import ScriptedProvider

USAGE = ProviderUsage(prompt_tokens=50, completion_tokens=20)
SYSTEM = "system — हिन्दी"
USER = "user message\nwith <<<delimiters>>> and é"


def make(tmp_path, script, **kw):
    evidence = EvidenceFiles(tmp_path / "evidence")
    journal = JournalWriter(evidence.journal_path, "run1")
    journal.append("run_started")
    inner = ScriptedProvider(script)
    wrapper = CapturingProvider(inner, journal, evidence, **kw)
    return wrapper, inner, journal, evidence


def journal_of(wrapper):
    return wrapper._journal


def one_question(wrapper, qid="q1", n=1):
    if not journal_of(wrapper).state.question(qid).started:
        journal_of(wrapper).append("question_started", question_id=qid, request_id=1, idempotency_key="k",
                                   input_sha256="c" * 64)
    wrapper.begin_question(qid)
    try:
        return [wrapper.generate(SYSTEM, USER) for _ in range(n)]
    finally:
        wrapper.end_question()


def test_success_records_hashes_usage_latency_and_raw_answer(tmp_path):
    ticks = iter([10.0, 10.25])
    wrapper, _inner, journal, _evidence = make(tmp_path, [completed("raw [1] [9]", USAGE)],
                                               clock=lambda: next(ticks))
    (result,) = one_question(wrapper)
    assert result.content == "raw [1] [9]"  # the pipeline gets the provider's own result, unchanged
    inv = journal.state.questions["q1"].invocations[1]
    assert (inv.kind, inv.call_index, inv.finished, inv.result_kind) == ("call", 1, True, "completed")
    assert (inv.prompt_tokens, inv.completion_tokens, inv.generate_ms) == (50, 20, 250)
    assert (inv.system_sha256, inv.user_sha256) == (sha256_text(SYSTEM), sha256_text(USER))
    assert (inv.raw_answer_sha256, inv.raw_answer_chars) == (sha256_text("raw [1] [9]"), 11)
    assert journal.state.calls_started == 1 and journal.state.refused == 0


def test_exact_prompt_is_captured_byte_for_byte(tmp_path):
    wrapper, inner, _, evidence = make(tmp_path, [completed("a", USAGE)])
    one_question(wrapper)
    assert inner.calls == [(SYSTEM, USER)]
    assert evidence.read_prompts("q1") == {1: (SYSTEM, USER)}
    assert (evidence.directory / "prompts.jsonl").read_bytes().count(b"\n") == 1


def test_journal_holds_no_prompt_or_answer_text(tmp_path):
    wrapper, _, _, evidence = make(tmp_path, [completed("SECRET-RAW-ANSWER", USAGE)])
    one_question(wrapper)
    text = evidence.journal_path.read_text(encoding="utf-8")
    assert "SECRET-RAW-ANSWER" not in text and "delimiters" not in text and SYSTEM not in text


def test_rate_limit_is_recorded_with_retry_after(tmp_path):
    wrapper, _, journal, evidence = make(tmp_path, [rate_limited(1500), completed("ok", USAGE)])
    one_question(wrapper, n=2)
    first, second = journal.state.questions["q1"].invocations.values()
    assert (first.result_kind, first.error_code, first.retry_after_ms) == ("rate_limited", "provider_rate_limited", 1500)
    assert first.raw_answer_sha256 is None
    assert (second.call_index, second.result_kind) == (2, "completed")
    assert evidence.read_raw_answers("q1") == {2: "ok"}  # only completed answers have a raw answer


@pytest.mark.parametrize(("result", "kind", "code"), [
    (rejected(), "rejected", "provider_rejected"),
    (uncertain(), "uncertain", "provider_unavailable"),
])
def test_rejection_and_uncertain_results_are_recorded(tmp_path, result, kind, code):
    wrapper, _, journal, _ = make(tmp_path, [result])
    one_question(wrapper)
    inv = journal.state.questions["q1"].invocations[1]
    assert (inv.result_kind, inv.error_code) == (kind, code)


def test_unusable_result_keeps_its_usage(tmp_path):
    wrapper, _, journal, evidence = make(tmp_path, [unusable(USAGE)])
    one_question(wrapper)
    inv = journal.state.questions["q1"].invocations[1]
    assert (inv.result_kind, inv.error_code, inv.prompt_tokens, inv.completion_tokens) == (
        "unusable", "invalid_response", 50, 20)
    assert inv.raw_answer_sha256 is None and evidence.read_raw_answers("q1") == {}


def test_exception_is_recorded_by_class_only_and_reraised(tmp_path):
    wrapper, _, journal, _ = make(tmp_path, [RuntimeError("EXCEPTION-TEXT-MUST-NOT-LEAK")])
    with pytest.raises(RuntimeError):
        one_question(wrapper)
    inv = journal.state.questions["q1"].invocations[1]
    assert (inv.finished, inv.result_kind, inv.raised_class, inv.error_code) == (True, "raised", "RuntimeError", None)
    assert "EXCEPTION-TEXT-MUST-NOT-LEAK" not in open(journal._path, encoding="utf-8").read()  # noqa: SIM115


def test_a_non_provider_result_is_a_recorded_failure(tmp_path):
    wrapper, _, journal, _ = make(tmp_path, [None])  # type: ignore[list-item]
    with pytest.raises(TypeError):
        one_question(wrapper)
    assert journal.state.questions["q1"].invocations[1].raised_class == "TypeError"


def test_call_started_is_durable_before_the_provider_runs(tmp_path):
    seen = []

    def spy(_n):
        seen.append(replay_journal(evidence.journal_path).questions["q1"].invocations[1].finished)

    evidence = EvidenceFiles(tmp_path / "e")
    journal = JournalWriter(evidence.journal_path, "run1")
    journal.append("run_started")
    wrapper = CapturingProvider(ScriptedProvider([completed("x", USAGE)], on_call=spy), journal, evidence)
    one_question(wrapper)
    assert seen == [False]  # on disk as started, not finished, while the provider was running
    assert (evidence.directory / "prompts.jsonl").exists()


def test_question_limit_refuses_the_third_invocation_without_calling(tmp_path):
    wrapper, inner, journal, _ = make(tmp_path, [rate_limited(10), rate_limited(10)])
    results = one_question(wrapper, n=3)
    assert len(inner.calls) == 2
    assert results[2].kind is ProviderResultKind.REJECTED and results[2].error_code == "provider_rejected"
    q = journal.state.questions["q1"]
    assert (q.calls_started, q.refusals, q.invocations[3].refusal_reason) == (2, 1, "question_limit")


def test_run_cap_counts_every_started_call_and_refuses_after_it(tmp_path):
    wrapper, inner, journal, _ = make(tmp_path, [completed("a", USAGE), completed("b", USAGE)], call_cap=2)
    one_question(wrapper, "q1")
    one_question(wrapper, "q2")
    refused = one_question(wrapper, "q3")[0]
    assert len(inner.calls) == 2 and refused.error_code == "provider_rejected"
    assert journal.state.calls_started == 2 and journal.state.refused == 1
    assert journal.state.questions["q3"].invocations[1].refusal_reason == "run_cap"
    assert wrapper.remaining_capacity() == 0


def test_retries_count_against_the_run_cap(tmp_path):
    wrapper, _, journal, _ = make(tmp_path, [rate_limited(10), completed("a", USAGE)], call_cap=2)
    one_question(wrapper, n=2)
    assert journal.state.calls_started == 2 and wrapper.remaining_capacity() == 0
    assert not wrapper.can_admit_question("q2")


def test_admission_reserves_both_possible_calls(tmp_path):
    wrapper, _, _, _ = make(tmp_path, [completed("a", USAGE)], call_cap=3)
    assert wrapper.can_admit_question("q1")
    one_question(wrapper)  # 1 of 3 used
    assert wrapper.can_admit_question("q2")  # 2 remain: both possible calls fit
    wrapper2, _, _, _ = make(tmp_path / "other", [completed("a", USAGE), completed("b", USAGE)], call_cap=3)
    one_question(wrapper2, "q1")
    one_question(wrapper2, "q2")
    assert not wrapper2.can_admit_question("q3")  # 1 remains: a retry could not be honoured


def test_cap_arguments_are_bounded(tmp_path):
    evidence = EvidenceFiles(tmp_path / "e")
    journal = JournalWriter(evidence.journal_path, "r")
    for bad in (0, -1, PROVIDER_CALL_CAP + 1, True, "48"):
        with pytest.raises(ValueError):
            CapturingProvider(ScriptedProvider([]), journal, evidence, call_cap=bad)  # type: ignore[arg-type]
    with pytest.raises(ValueError):
        CapturingProvider(ScriptedProvider([]), journal, evidence, max_calls_per_question=3)


def test_invoking_outside_a_question_is_refused(tmp_path):
    wrapper, inner, _, _ = make(tmp_path, [])
    with pytest.raises(EvidenceError):
        wrapper.generate(SYSTEM, USER)
    assert inner.calls == []


def test_replay_reproduces_the_live_state(tmp_path):
    wrapper, _, journal, evidence = make(tmp_path, [rate_limited(10), completed("ok", USAGE)])
    one_question(wrapper, n=2)
    replayed = replay_journal(evidence.journal_path)
    assert replayed.calls_started == journal.state.calls_started == 2
    assert replayed.questions["q1"].invocations.keys() == journal.state.questions["q1"].invocations.keys()
    assert replayed.run_id == "run1"


def test_resumed_journal_continues_the_invocation_sequence(tmp_path):
    wrapper, _, journal, evidence = make(tmp_path, [rate_limited(10)])
    one_question(wrapper)
    journal.close()
    journal2 = JournalWriter(evidence.journal_path, "run1")
    assert journal2.resumed and journal2.state.calls_started == 1
    wrapper2 = CapturingProvider(ScriptedProvider([completed("ok", USAGE)]), journal2, evidence)
    one_question(wrapper2)
    assert sorted(journal2.state.questions["q1"].invocations) == [1, 2]


def test_a_torn_final_line_is_repaired_and_a_bad_middle_line_is_refused(tmp_path):
    wrapper, _, journal, evidence = make(tmp_path, [completed("a", USAGE)])
    one_question(wrapper)
    journal.close()
    good = evidence.journal_path.read_bytes()
    evidence.journal_path.write_bytes(good + b'{"seq": 99, "ev')
    events, torn = read_journal(evidence.journal_path)
    assert torn and len(events) == good.count(b"\n")
    repaired = JournalWriter(evidence.journal_path, "run1")
    assert repaired.repaired_torn_tail and evidence.journal_path.read_bytes() == good
    repaired.close()
    evidence.journal_path.write_bytes(b"not json\n" + good)
    with pytest.raises(EvidenceError):
        read_journal(evidence.journal_path)


def test_unknown_events_are_refused(tmp_path):
    evidence = EvidenceFiles(tmp_path / "e")
    journal = JournalWriter(evidence.journal_path, "r")
    with pytest.raises(EvidenceError):
        journal.append("something_else")


def test_dangling_call_is_visible_as_evidence_of_a_crash(tmp_path):
    evidence = EvidenceFiles(tmp_path / "e")
    journal = JournalWriter(evidence.journal_path, "r")
    journal.append("run_started")
    journal.append("question_started", question_id="q1", request_id=1, idempotency_key="k", input_sha256="c" * 64)
    journal.append("invocation", question_id="q1", invocation_index=1)
    journal.append("call_started", question_id="q1", invocation_index=1, call_index=1,
                   system_sha256="a" * 64, user_sha256="b" * 64)
    assert journal.state.questions["q1"].dangling


def test_evidence_inside_a_git_working_tree_is_refused(tmp_path):
    repo = tmp_path / "repo"
    (repo / ".git").mkdir(parents=True)
    with pytest.raises(EvidenceError):
        EvidenceFiles(repo / "eval" / "evidence")
    assert EvidenceFiles(tmp_path / "outside").directory.exists()


def test_journal_lines_are_canonical_json(tmp_path):
    wrapper, _, _, evidence = make(tmp_path, [completed("a", USAGE)])
    one_question(wrapper)
    for line in evidence.journal_path.read_text(encoding="utf-8").splitlines():
        obj = json.loads(line)
        assert line == json.dumps(obj, sort_keys=True, separators=(",", ":"), ensure_ascii=False)


# ---------------------------------------------------------------- journal integrity (replay is strict)


H = "a" * 64


def write_events(path, events, run_id="run1"):
    """Hand-written journal lines, to test what replay accepts. ``seq`` is the position unless given."""
    lines = []
    for position, event in enumerate(events, 1):
        record = {"seq": position, "ts": "2026-01-01T00:00:00.000000Z", "run_id": run_id, **event}
        lines.append(json.dumps(record, sort_keys=True, separators=(",", ":")))
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


START = [{"event": "run_started"},
         {"event": "question_started", "question_id": "q1", "request_id": 1, "idempotency_key": "k",
          "input_sha256": H}]
INV = {"event": "invocation", "question_id": "q1", "invocation_index": 1}
CALL = {"event": "call_started", "question_id": "q1", "invocation_index": 1, "call_index": 1,
        "system_sha256": H, "user_sha256": H}
DONE = {"event": "call_finished", "question_id": "q1", "invocation_index": 1, "result_kind": "rejected",
        "error_code": "provider_rejected"}
FIN = {"event": "question_finished", "question_id": "q1", "retry_sleep_ms": 0,
       "outcome": {"pipeline_outcome": "failed"}}


def test_a_well_formed_hand_written_history_replays(tmp_path):
    write_events(tmp_path / "j", [*START, INV, CALL, DONE, FIN])
    state = replay_journal(tmp_path / "j")
    assert state.questions["q1"].finished and state.calls_started == 1


@pytest.mark.parametrize(("name", "events"), [
    ("first event is not run_started", [{"event": "run_resumed"}]),
    ("a second run_started", [*START, {"event": "run_started"}]),
    ("call_started without its invocation", [*START, CALL]),
    ("call_finished without call_started", [*START, INV, DONE]),
    ("duplicate invocation index", [*START, INV, INV]),
    ("invocation index skips", [*START, {**INV, "invocation_index": 2}]),
    ("second call_finished", [*START, INV, CALL, DONE, DONE]),
    ("call_index out of order", [*START, INV, {**CALL, "call_index": 2}]),
    ("bad prompt hash", [*START, INV, {**CALL, "system_sha256": "xyz"}]),
    ("unknown refusal reason", [*START, INV, {"event": "call_refused", "question_id": "q1",
                                              "invocation_index": 1, "reason": "because"}]),
    ("question event before question_started", [{"event": "run_started"}, INV]),
    ("question_started twice", [*START, START[1]]),
    ("question_finished with an undecided invocation", [*START, INV, FIN]),
    ("event after question_finished", [*START, INV, CALL, DONE, FIN, INV]),
    ("question_finished disagrees with the cumulative sleep", [*START, {**FIN, "retry_sleep_ms": 5}]),
    ("sleep total goes backwards", [*START, {"event": "retry_sleep", "question_id": "q1", "ms": 5},
                                    {"event": "retry_sleep", "question_id": "q1", "ms": 2}]),
])
def test_replay_rejects_malformed_histories(tmp_path, name, events):
    write_events(tmp_path / "j", events)
    with pytest.raises(EvidenceError):
        replay_journal(tmp_path / "j")


def test_replay_rejects_sequence_gaps_repeats_and_a_foreign_run(tmp_path):
    path = tmp_path / "j"
    write_events(path, START)
    lines = path.read_text().splitlines()
    path.write_text(lines[0] + "\n" + lines[0] + "\n")  # seq 1 twice
    with pytest.raises(EvidenceError):
        replay_journal(path)
    path.write_text(lines[0] + "\n" + lines[1].replace('"seq":2', '"seq":3') + "\n")  # gap
    with pytest.raises(EvidenceError):
        replay_journal(path)
    path.write_text(lines[0] + "\n" + lines[1].replace('"run1"', '"other"') + "\n")  # run changes mid-file
    with pytest.raises(EvidenceError):
        replay_journal(path)


def test_a_journal_of_another_run_cannot_be_resumed(tmp_path):
    write_events(tmp_path / "j", START, run_id="run1")
    with pytest.raises(EvidenceError):
        JournalWriter(tmp_path / "j", "run2")
    assert JournalWriter(tmp_path / "j", "run1").resumed


def test_retry_sleep_is_cumulative_in_the_replayed_state(tmp_path):
    write_events(tmp_path / "j", [*START, {"event": "retry_sleep", "question_id": "q1", "ms": 1000},
                                  {"event": "question_resumed", "question_id": "q1"},
                                  {"event": "retry_sleep", "question_id": "q1", "ms": 1600}])
    assert replay_journal(tmp_path / "j").questions["q1"].retry_sleep_ms == 1600


def test_only_genuine_interruption_counts_as_interruption_evidence(tmp_path):
    write_events(tmp_path / "j", [*START, {"event": "question_error", "question_id": "q1", "error_class": "X"},
                                  {"event": "question_resumed", "question_id": "q1"}])
    q = replay_journal(tmp_path / "j").questions["q1"]
    assert (q.errors, q.interruptions) == (1, 0)  # an ordinary error then a restart is not process death
    write_events(tmp_path / "j", [*START, {"event": "question_resumed", "question_id": "q1"}])
    assert replay_journal(tmp_path / "j").questions["q1"].interruptions == 1  # a restart with no error: it died
    write_events(tmp_path / "j", [*START, {"event": "question_interrupted", "question_id": "q1"}])
    assert replay_journal(tmp_path / "j").questions["q1"].interruptions == 1


def test_a_resume_after_a_crash_keeps_the_undecided_call_as_dangling_evidence(tmp_path):
    write_events(tmp_path / "j", [*START, INV, CALL, {"event": "question_resumed", "question_id": "q1"},
                                  {**INV, "invocation_index": 2}])
    q = replay_journal(tmp_path / "j").questions["q1"]
    assert q.dangling and 1 in q.abandoned and q.pending == 2


# ---------------------------------------------------------------- evidence files (prompts and raw answers)


def test_a_malformed_middle_line_in_an_evidence_file_is_an_integrity_failure(tmp_path):
    evidence = EvidenceFiles(tmp_path / "e")
    evidence.write_prompt("q1", 1, "s", "u")
    evidence.write_prompt("q1", 2, "s", "u")
    good = evidence.prompts_path.read_bytes().split(b"\n")
    evidence.prompts_path.write_bytes(good[0] + b"\n{broken\n" + good[1] + b"\n")
    with pytest.raises(EvidenceError):
        evidence.read_prompts("q1")


@pytest.mark.parametrize("line", [b'{"question_id":"q1","invocation_index":1}', b"[]", b'{"question_id":1}'])
def test_a_well_formed_but_wrong_evidence_record_is_refused(tmp_path, line):
    evidence = EvidenceFiles(tmp_path / "e")
    evidence.raw_answers_path.write_bytes(line + b"\n")
    with pytest.raises(EvidenceError):
        evidence.read_raw_answers("q1")


def test_a_repeated_evidence_record_is_refused(tmp_path):
    evidence = EvidenceFiles(tmp_path / "e")
    evidence.write_raw_answer("q1", 1, "a")
    evidence.write_raw_answer("q1", 1, "b")
    with pytest.raises(EvidenceError):
        evidence.read_raw_answers("q1")


def test_a_torn_final_evidence_line_is_tolerated_and_repaired_on_reopen(tmp_path):
    evidence = EvidenceFiles(tmp_path / "e")
    evidence.write_prompt("q1", 1, "s", "u")
    with open(evidence.prompts_path, "ab") as handle:
        handle.write(b'{"question_id":"q1","invoc')
    assert evidence.read_prompts("q1") == {1: ("s", "u")}
    reopened = EvidenceFiles(tmp_path / "e")
    reopened.write_prompt("q1", 2, "s2", "u2")
    assert reopened.read_prompts("q1") == {1: ("s", "u"), 2: ("s2", "u2")}


# ---------------------------------------------------------------- journal tail handling (missing newline)


def test_a_valid_final_event_without_a_newline_is_kept_and_the_next_append_starts_a_new_line(tmp_path):
    path = tmp_path / "j"
    write_events(path, [*START, INV, CALL, DONE])
    unterminated = path.read_bytes().rstrip(b"\n")  # the last record is complete JSON but has no newline
    path.write_bytes(unterminated)
    events, torn = read_journal(path)
    assert not torn and len(events) == 5  # nothing is dropped
    journal = JournalWriter(path, "run1")
    assert journal.repaired_missing_newline and not journal.repaired_torn_tail
    assert path.read_bytes() == unterminated + b"\n"  # the valid bytes are untouched, only the newline is added
    journal.append("question_finished", question_id="q1", retry_sleep_ms=0, outcome={"pipeline_outcome": "failed"})
    journal.close()
    lines = path.read_bytes().split(b"\n")
    assert lines[-1] == b"" and len(lines) == 7  # six records, each on its own line
    state = replay_journal(path)
    assert state.events == 6 and state.questions["q1"].finished  # strict replay still accepts the whole history


def test_a_torn_final_record_is_truncated_byte_for_byte_and_appending_continues(tmp_path):
    path = tmp_path / "j"
    write_events(path, START)
    good = path.read_bytes()
    path.write_bytes(good + b'{"seq":3,"event":"inv')
    journal = JournalWriter(path, "run1")
    assert journal.repaired_torn_tail and not journal.repaired_missing_newline
    assert path.read_bytes() == good
    journal.append("run_stopped", reason="x")
    journal.close()
    assert replay_journal(path).events == 3


def test_a_malformed_middle_record_stays_rejected_and_a_failed_open_leaves_the_file_alone(tmp_path):
    path = tmp_path / "j"
    write_events(path, START)
    lines = path.read_bytes().split(b"\n")
    path.write_bytes(lines[0] + b"\n{bad\n" + lines[1] + b"\n")
    with pytest.raises(EvidenceError):
        JournalWriter(path, "run1")
    foreign = tmp_path / "k"
    write_events(foreign, START, run_id="other")
    unterminated = foreign.read_bytes().rstrip(b"\n")
    foreign.write_bytes(unterminated)
    with pytest.raises(EvidenceError):
        JournalWriter(foreign, "run1")
    assert foreign.read_bytes() == unterminated  # a journal that does not replay is never modified


def test_a_complete_journal_ending_in_a_newline_is_not_modified_on_open(tmp_path):
    path = tmp_path / "j"
    write_events(path, START)
    before = path.read_bytes()
    journal = JournalWriter(path, "run1")
    assert not journal.repaired_missing_newline and not journal.repaired_torn_tail
    journal.close()
    assert path.read_bytes() == before


# ---------------------------------------------------------------- blank lines, run stop/resume order, input identity


def test_a_blank_journal_line_is_rejected_but_the_normal_trailing_newline_is_not(tmp_path):
    path = tmp_path / "j"
    write_events(path, START)
    lines = path.read_bytes().split(b"\n")[:-1]
    path.write_bytes(b"\n".join(lines) + b"\n")  # one trailing newline: valid
    assert replay_journal(path).events == 2
    path.write_bytes(lines[0] + b"\n\n" + lines[1] + b"\n")  # blank between valid events
    with pytest.raises(EvidenceError):
        replay_journal(path)
    path.write_bytes(b"\n".join(lines) + b"\n\n")  # an extra blank line after the final event
    with pytest.raises(EvidenceError):
        replay_journal(path)
    path.write_bytes(b"\n" + b"\n".join(lines) + b"\n")  # a leading blank line
    with pytest.raises(EvidenceError):
        read_journal(path)
    path.write_bytes(b"\n")  # a file that is only a blank line
    with pytest.raises(EvidenceError):
        read_journal(path)


def test_opening_a_journal_with_a_blank_line_is_refused_and_leaves_it_untouched(tmp_path):
    path = tmp_path / "j"
    write_events(path, START)
    lines = path.read_bytes().split(b"\n")
    broken = lines[0] + b"\n\n" + lines[1] + b"\n"
    path.write_bytes(broken)
    with pytest.raises(EvidenceError):
        JournalWriter(path, "run1")
    assert path.read_bytes() == broken


def test_a_blank_line_in_an_evidence_file_is_an_integrity_failure(tmp_path):
    evidence = EvidenceFiles(tmp_path / "e")
    evidence.write_prompt("q1", 1, "s", "u")
    evidence.prompts_path.write_bytes(evidence.prompts_path.read_bytes() + b"\n")
    with pytest.raises(EvidenceError):
        evidence.read_prompts("q1")


STOP = {"event": "run_stopped", "reason": "completed"}
RESUME = {"event": "run_resumed"}


def test_a_stopped_run_accepts_no_question_events_until_it_is_resumed(tmp_path):
    path = tmp_path / "j"
    write_events(path, [*START, STOP, RESUME, INV, CALL, DONE, FIN])  # stop, explicit resume, then work
    assert replay_journal(path).questions["q1"].finished
    write_events(path, [*START, STOP, INV])
    with pytest.raises(EvidenceError):
        replay_journal(path)
    write_events(path, [*START, STOP, {"event": "question_resumed", "question_id": "q1"}])
    with pytest.raises(EvidenceError):
        replay_journal(path)
    write_events(path, [*START, STOP, STOP])  # a stopped run cannot stop again
    with pytest.raises(EvidenceError):
        replay_journal(path)


def test_resuming_without_a_prior_stop_is_the_crash_case_and_stays_valid(tmp_path):
    path = tmp_path / "j"
    write_events(path, [*START, RESUME, {"event": "question_resumed", "question_id": "q1"}])
    assert replay_journal(path).questions["q1"].interruptions == 1


def test_a_run_cannot_stop_with_an_undecided_invocation(tmp_path):
    path = tmp_path / "j"
    write_events(path, [*START, INV, STOP])
    with pytest.raises(EvidenceError):
        replay_journal(path)


@pytest.mark.parametrize("bad", [None, "short", "g" * 64, 5])
def test_question_started_needs_a_valid_input_identity(tmp_path, bad):
    path = tmp_path / "j"
    event = {**START[1]}
    if bad is None:
        del event["input_sha256"]
    else:
        event["input_sha256"] = bad
    write_events(path, [START[0], event])
    with pytest.raises(EvidenceError):
        replay_journal(path)


# ---------------------------------------------------------------------------------- the minimum call interval
class FakeTime:
    """A clock that only moves when told to (``advance``) or when the wrapper sleeps."""

    def __init__(self):
        self.now = 1000.0
        self.slept = []

    def clock(self):
        return self.now

    def sleep(self, seconds):
        self.slept.append(seconds)
        self.now += seconds

    def advance(self, seconds):
        self.now += seconds


def paced(tmp_path, script, interval=14.0, **kw):
    fake = FakeTime()
    wrapper, inner, journal, evidence = make(tmp_path, script, min_call_interval_seconds=interval, clock=fake.clock,
                                             sleep=fake.sleep, **kw)
    return wrapper, inner, journal, fake


def started_events(journal):
    return [e for e in read_journal(journal._path)[0] if e["event"] == "call_started"]


def test_the_first_call_of_a_process_never_waits_and_records_a_zero_wait(tmp_path):
    wrapper, _, journal, fake = paced(tmp_path, [completed("a", USAGE)])
    one_question(wrapper)
    assert fake.slept == []
    assert [e["wait_ms"] for e in started_events(journal)] == [0]


def test_a_zero_interval_never_waits_whatever_the_spacing(tmp_path):
    wrapper, _, journal, fake = paced(tmp_path, [completed("a", USAGE), completed("b", USAGE)], interval=0.0)
    one_question(wrapper, "q1")
    one_question(wrapper, "q2")  # no time has passed between the two starts
    assert fake.slept == [] and [e["wait_ms"] for e in started_events(journal)] == [0, 0]
    direct, _, _, _ = make(tmp_path / "direct", [completed("a", USAGE)])  # the default is off
    assert direct._min_interval == 0.0


def test_the_next_call_waits_for_the_rest_of_the_interval_measured_start_to_start(tmp_path):
    wrapper, _, journal, fake = paced(tmp_path, [completed("a", USAGE), completed("b", USAGE)])
    one_question(wrapper, "q1")
    first_start = wrapper._last_call_start
    fake.advance(3.0)  # the first call and the pipeline's own work took 3 s after it started
    one_question(wrapper, "q2")
    assert fake.slept == [pytest.approx(11.0)]
    assert wrapper._last_call_start - first_start == pytest.approx(14.0)
    assert [e["wait_ms"] for e in started_events(journal)] == [0, 11000]


def test_the_interval_runs_from_the_previous_start_not_the_previous_end(tmp_path):
    wrapper, inner, _, fake = paced(tmp_path, [completed("a", USAGE), completed("b", USAGE)])
    inner._on_call = lambda n: fake.advance(5.0)  # every provider call takes 5 s
    one_question(wrapper, "q1")
    first_start = wrapper._last_call_start
    one_question(wrapper, "q2")
    assert fake.slept == [pytest.approx(9.0)]  # 14 s after the start, i.e. 9 s after the end of a 5 s call
    assert wrapper._last_call_start - first_start == pytest.approx(14.0)


def test_a_call_made_after_more_than_the_interval_does_not_wait(tmp_path):
    wrapper, _, journal, fake = paced(tmp_path, [completed("a", USAGE), completed("b", USAGE)])
    one_question(wrapper, "q1")
    fake.advance(20.0)
    one_question(wrapper, "q2")
    assert fake.slept == [] and [e["wait_ms"] for e in started_events(journal)] == [0, 0]


@pytest.mark.parametrize(("retry_after", "expected_wait"), [(4.0, 10.0), (13.5, 0.5), (15.0, None)])
def test_a_retry_respects_both_the_retry_after_sleep_and_the_interval(tmp_path, retry_after, expected_wait):
    """The pipeline sleeps ``retry-after`` before the retry; that time counts toward the interval, so the retry starts
    at least ``max(retry_after, interval)`` after the call it retries (never less than either)."""
    wrapper, _, journal, fake = paced(tmp_path, [rate_limited(int(retry_after * 1000)), completed("b", USAGE)])
    journal.append("question_started", question_id="q1", request_id=1, idempotency_key="k", input_sha256="c" * 64)
    wrapper.begin_question("q1")
    wrapper.generate(SYSTEM, USER)
    first_start = wrapper._last_call_start
    fake.advance(retry_after)  # the pipeline's own ``sleep(retry_after_ms / 1000)``
    wrapper.generate(SYSTEM, USER)
    wrapper.end_question()
    assert fake.slept == ([] if expected_wait is None else [pytest.approx(expected_wait)])
    assert wrapper._last_call_start - first_start >= max(retry_after, 14.0) - 1e-9


def test_the_wait_precedes_the_invocation_event_and_the_call_started_event(tmp_path):
    seen = []
    fake = FakeTime()
    wrapper, _, journal, _ = make(tmp_path, [completed("a", USAGE), completed("b", USAGE)],
                                  min_call_interval_seconds=14.0, clock=fake.clock,
                                  sleep=lambda seconds: (seen.append([e["event"] for e in read_journal(journal._path)[0]]),
                                                         fake.sleep(seconds)))
    one_question(wrapper, "q1")
    fake.advance(1.0)
    one_question(wrapper, "q2")
    assert len(seen) == 1 and seen[0][-1] == "question_started"  # no invocation, no call_started, no prompt yet
    events = [e["event"] for e in read_journal(journal._path)[0]]
    assert events[-3:-1] == ["invocation", "call_started"]


def test_a_call_that_raises_still_counts_as_a_start(tmp_path):
    wrapper, _, _, fake = paced(tmp_path, [RuntimeError("boom"), completed("b", USAGE)])
    with pytest.raises(RuntimeError):
        one_question(wrapper, "q1")
    fake.advance(2.0)
    one_question(wrapper, "q2")
    assert fake.slept == [pytest.approx(12.0)]


def test_refused_calls_never_wait_and_never_move_the_interval(tmp_path):
    # run cap
    wrapper, inner, journal, fake = paced(tmp_path / "cap", [completed("a", USAGE)], call_cap=1)
    one_question(wrapper, "q1")
    start = wrapper._last_call_start
    fake.advance(1.0)
    refused = one_question(wrapper, "q2")[0]
    assert refused.error_code == "provider_rejected" and fake.slept == [] and wrapper._last_call_start == start
    assert journal.state.questions["q2"].invocations[1].refusal_reason == "run_cap"
    # per-question limit
    wrapper, inner, journal, fake = paced(tmp_path / "limit", [rate_limited(10), rate_limited(10)])
    one_question(wrapper, "q1", n=2)
    slept_for_two = list(fake.slept)
    wrapper.begin_question("q1")
    start = wrapper._last_call_start
    third = wrapper.generate(SYSTEM, USER)  # the third invocation of the question
    wrapper.end_question()
    assert third.error_code == "provider_rejected" and fake.slept == slept_for_two and wrapper._last_call_start == start
    assert journal.state.questions["q1"].invocations[3].refusal_reason == "question_limit"
    # run token budget: the first call fits and its actual usage leaves no room for another reservation
    big = ProviderUsage(prompt_tokens=4000, completion_tokens=400)
    wrapper, inner, journal, fake = paced(tmp_path / "budget", [completed("a", big)],
                                          budget_gate=RunTokenBudget(MAX_REQUEST_RESERVATION))
    one_question(wrapper, "q1")
    start = wrapper._last_call_start
    fake.advance(1.0)
    refused = one_question(wrapper, "q2")[0]
    assert refused.error_code == "provider_rejected" and fake.slept == [] and wrapper._last_call_start == start
    assert journal.state.questions["q2"].invocations[1].refusal_reason == "run_budget"


def test_an_execution_gate_refusal_never_waits(tmp_path):
    class Gate:
        ok = True

        def verify(self):
            if not self.ok:
                raise RuntimeError("identity differs")

    gate = Gate()
    wrapper, inner, _, fake = paced(tmp_path, [completed("a", USAGE), completed("b", USAGE)], execution_gate=gate)
    one_question(wrapper, "q1")
    fake.advance(1.0)
    gate.ok = False
    with pytest.raises(ExecutionRefused):
        one_question(wrapper, "q2")
    assert fake.slept == [] and len(inner.calls) == 1


class CountingGate:
    """Verifies ``passes`` times, then refuses."""

    def __init__(self, passes):
        self.passes, self.calls = passes, 0

    def verify(self):
        self.calls += 1
        if self.calls > self.passes:
            raise RuntimeError("identity differs")


def test_a_refusal_by_the_second_verification_leaves_no_trace(tmp_path):
    # q1 passes both checks (2 verifications); q2 passes the first and is refused by the second, after the wait.
    gate = CountingGate(passes=3)
    wrapper, inner, journal, fake = paced(tmp_path, [completed("a", USAGE), completed("b", USAGE)],
                                          execution_gate=gate, budget_gate=RunTokenBudget(217_152))
    one_question(wrapper, "q1")
    last_start, spent = wrapper._last_call_start, compute_budget_state(journal.state).spent
    fake.advance(1.0)
    with pytest.raises(ExecutionRefused):
        one_question(wrapper, "q2")
    assert fake.slept == [pytest.approx(13.0)]  # the wait did happen before the second verification
    assert len(inner.calls) == 1  # no provider call
    q2 = journal.state.questions["q2"]
    assert q2.invocations == {} and q2.pending is None and not q2.dangling  # nothing journaled, nothing dangling
    assert journal.state.calls_started == 1  # no call counted
    assert compute_budget_state(journal.state).spent == spent  # no budget charged
    assert wrapper._last_call_start == last_start  # the interval did not move
    assert [e["event"] for e in read_journal(journal._path)[0]].count("invocation") == 1


def test_the_gate_is_verified_twice_for_a_paced_call_and_once_for_a_refused_one(tmp_path):
    gate = CountingGate(passes=10)
    wrapper, _, journal, _ = paced(tmp_path, [completed("a", USAGE), completed("b", USAGE), completed("c", USAGE)],
                                   call_cap=1, execution_gate=gate)
    one_question(wrapper, "q1")
    assert gate.calls == 2  # before the refusal decision, and again after the wait (a first call waits 0 s)
    one_question(wrapper, "q2")  # refused by the run cap: decided first, so one verification, no wait, no second
    assert gate.calls == 3
    assert journal.state.questions["q2"].invocations[1].refusal_reason == "run_cap"


@pytest.mark.parametrize("bad", [-1, -0.5, float("nan"), float("inf"), True, "14", None])
def test_the_interval_argument_must_be_a_finite_non_negative_number(tmp_path, bad):
    evidence = EvidenceFiles(tmp_path / "e")
    journal = JournalWriter(evidence.journal_path, "r")
    with pytest.raises(ValueError):
        CapturingProvider(ScriptedProvider([]), journal, evidence, min_call_interval_seconds=bad)  # type: ignore[arg-type]
