"""CP5 step 3b: runner safety and command line, with a fake provider only.

An autouse fixture makes any database connection or socket connection fail the test.
"""

import json
import socket

import pytest
import sqlalchemy

from app.rag import tag_experiment as ex
from app.rag import tag_experiment_cli as cli
from app.rag import tag_experiment_pacing as pacing
from app.rag.chat_provider import (
    ProviderUsage,
    completed,
    rate_limited,
    rejected,
    uncertain,
    unusable,
)

CASES, CASES_HASH = ex.load_cases()
FACTS = {"model": "fake", "temperature": 0.2, "reasoning_effort": "low"}
USAGE = ProviderUsage(100, 20)
EPOCH = 1_796_364_000.0  # a fixed "now" for the fake clock
BUDGET = 10_000_000  # a daily budget that never binds
DAILY = ("--daily-budget", str(BUDGET))


@pytest.fixture(autouse=True)
def no_database_and_no_network(monkeypatch):
    def refuse(*args, **kwargs):
        raise AssertionError("no database or network in these tests")

    monkeypatch.setattr(sqlalchemy.engine.Engine, "connect", refuse)
    monkeypatch.setattr(socket.socket, "connect", refuse)


class FakeProvider:
    """Replies from a script, then with a completed answer."""

    def __init__(self, *script):
        self.script = list(script)
        self.calls = []
        self.closed = 0

    def generate(self, system_message, user_message):
        self.calls.append((system_message, user_message))
        reply = self.script.pop(0) if self.script else completed("ok", USAGE)
        if isinstance(reply, BaseException):
            raise reply
        return reply

    def close(self):
        self.closed += 1


class Clock:
    def __init__(self):
        self.now, self.sleeps = EPOCH, []

    def __call__(self):
        return self.now

    def sleep(self, seconds):
        self.sleeps.append(seconds)
        self.now += seconds


# Sessions on one directory share a clock, as real sessions share the wall clock.
CLOCKS = {}


def run(
    tmp_path, provider, *extra, calls=160, tokens=300_000, clock=None, daily=BUDGET
):
    clock = clock or CLOCKS.setdefault(tmp_path, Clock())
    lines = []
    code = cli.main(
        [
            "--execute-live",
            "--out-dir",
            str(tmp_path),
            "--max-calls",
            str(calls),
            "--max-tokens",
            str(tokens),
            "--daily-budget",
            str(daily),
            *extra,
        ],
        provider_factory=lambda: (provider, FACTS),
        sleep=clock.sleep,
        clock=clock,
        out=lines.append,
    )
    return code, lines


def summary(tmp_path):
    return json.loads((tmp_path / cli.SUMMARY_NAME).read_text(encoding="utf-8"))


def events(tmp_path):
    return cli.read_events(tmp_path / cli.RECORDS_NAME)


def started(tmp_path):
    return [cli._key(e) for e in events(tmp_path) if e["event"] == "call_started"]


def reserved_for(count):
    prompts = cli.prepare_all(CASES)
    return [
        cli.reservation(prompts[(c.case_id, c.variant)])
        for c in cli.build_schedule(CASES, 2)[:count]
    ]


# ---------- schedule ----------


def test_schedule_is_paired_and_alternates():
    schedule = cli.build_schedule(CASES, 2)
    assert len(schedule) == len({c.key for c in schedule}) == 144
    pairs = [schedule[i : i + 2] for i in range(0, 144, 2)]
    for first, second in pairs:
        assert (first.case_id, first.repeat) == (second.case_id, second.repeat)
        assert {first.variant, second.variant} == {"v1", "v3"}
    leading = {(p[0].case_id, p[0].repeat): p[0].variant for p in pairs}
    assert [leading[(c.case_id, 1)] for c in CASES[:4]] == ["v1", "v3", "v1", "v3"]
    for case in CASES:
        assert leading[(case.case_id, 1)] != leading[(case.case_id, 2)]


def test_pilot_is_one_case_per_category():
    pilot = cli.pilot_cases(CASES)
    assert len(pilot) == 12 == len({c.category for c in pilot})
    assert len(cli.build_schedule(pilot, cli.PILOT_REPEATS)) == 24


# ---------- dry run ----------


@pytest.mark.parametrize(("extra", "calls"), [([], 144), (["--pilot"], 24)])
def test_dry_run_is_the_default_and_touches_nothing(
    tmp_path, monkeypatch, extra, calls
):
    monkeypatch.chdir(tmp_path)

    def factory():
        raise AssertionError("a dry run must not create a provider")

    lines = []
    code = cli.main(
        [*extra, "--out-dir", str(tmp_path)], provider_factory=factory, out=lines.append
    )
    assert code == cli.EXIT_OK
    text = "\n".join(lines)
    assert f"provider calls planned: {calls}" in text
    assert "no provider was created and nothing was written" in text
    assert "budget-01      3/3         unknown/unknown" in text
    assert list(tmp_path.iterdir()) == []


# ---------- refusals ----------


@pytest.mark.parametrize(
    "argv",
    [
        ["--execute-live"],
        ["--execute-live", "--max-calls", "1", "--max-tokens", "9"],
        ["--execute-live", "--out-dir", "OUT", "--max-tokens", "9"],
        ["--execute-live", "--out-dir", "OUT", "--max-calls", "1"],
        ["--execute-live", "--out-dir", "OUT", "--max-calls", "0", "--max-tokens", "9"],
        [
            "--execute-live",
            "--out-dir",
            "OUT",
            "--max-calls",
            "161",
            "--max-tokens",
            "9",
        ],
        [
            "--execute-live",
            "--out-dir",
            "OUT",
            "--max-calls",
            "1",
            "--max-tokens",
            "300001",
        ],
        ["--execute-live", "--out-dir", "rel", "--max-calls", "1", "--max-tokens", "9"],
        [
            "--execute-live",
            "--out-dir",
            "REPO",
            "--max-calls",
            "1",
            "--max-tokens",
            "9",
        ],
    ],
)
def test_live_runs_need_valid_limits_and_an_outside_directory(tmp_path, argv):
    swap = {"OUT": str(tmp_path), "REPO": str(cli.REPO_ROOT / "tests")}
    provider = FakeProvider()
    code = cli.main(
        [swap.get(a, a) for a in argv],
        provider_factory=lambda: (provider, FACTS),
        out=lambda line: None,
    )
    assert code == cli.EXIT_REFUSED and provider.calls == []
    assert list(tmp_path.iterdir()) == []


def test_a_changed_case_file_is_refused(tmp_path, monkeypatch):
    monkeypatch.setattr(ex, "APPROVED_CASES_SHA256", "0" * 64)
    provider = FakeProvider()
    code, lines = run(tmp_path, provider)
    assert code == cli.EXIT_REFUSED and provider.calls == []
    assert "approved" in lines[0]


def test_provider_setup_errors_show_only_the_class(tmp_path):
    def factory():
        raise ValueError("SECRET-KEY")

    lines = []
    argv = ["--execute-live", "--out-dir", str(tmp_path), "--max-calls", "1"]
    code = cli.main(
        [*argv, "--max-tokens", "9000", *DAILY],
        provider_factory=factory,
        out=lines.append,
    )
    assert code == cli.EXIT_REFUSED
    assert "ValueError" in lines[0] and "SECRET" not in lines[0]
    assert list(tmp_path.iterdir()) == []  # the lock is released


def test_a_second_session_is_locked_out(tmp_path):
    (tmp_path / cli.LOCK_NAME).write_text("")
    provider = FakeProvider()
    code, _ = run(tmp_path, provider)
    assert code == cli.EXIT_REFUSED and provider.calls == []
    assert (tmp_path / cli.LOCK_NAME).exists()  # not ours to remove


def test_damaged_evidence_is_not_appended_to(tmp_path):
    run(tmp_path, FakeProvider(rate_limited()))
    records = tmp_path / cli.RECORDS_NAME
    with records.open("ab") as handle:
        handle.write(b'{"event": "call_sta')  # a write cut short
    before = records.read_bytes()
    provider = FakeProvider()
    code, lines = run(tmp_path, provider)
    assert code == cli.EXIT_REFUSED and provider.calls == []
    assert "damaged" in lines[0] and records.read_bytes() == before


@pytest.mark.parametrize(
    "change", [{"calls": 10}, {"tokens": 200_000}, {"extra": ["--pilot"]}]
)
def test_a_directory_cannot_be_reused_for_a_different_run(tmp_path, change):
    run(tmp_path, FakeProvider(rate_limited()))
    provider = FakeProvider()
    extra = change.pop("extra", [])
    code, lines = run(tmp_path, provider, *extra, **change)
    assert code == cli.EXIT_REFUSED and provider.calls == []
    assert "different run" in lines[0]
    assert provider.closed == 0  # refused before a provider was even built


# ---------- journal integrity ----------


def valid_journal(tmp_path):
    """Lines 1-2 completed, 3-4 rejected, 5-6 completed, 7-8 rate limited."""
    provider = FakeProvider(
        completed("a [1]", USAGE), rejected(), completed("b", USAGE), rate_limited()
    )
    run(tmp_path, provider)
    assert len(provider.calls) == 4 and len(events(tmp_path)) == 8


def snapshot(tmp_path):
    return {p.name: p.read_bytes() for p in sorted(tmp_path.iterdir())}


def assert_refused_untouched(tmp_path):
    before = snapshot(tmp_path)
    built, lines = [], []
    argv = ["--execute-live", "--out-dir", str(tmp_path)]
    code = cli.main(
        [*argv, "--max-calls", "160", "--max-tokens", "300000", *DAILY],
        provider_factory=lambda: built.append(1),
        clock=CLOCKS.get(tmp_path) or Clock(),
        out=lines.append,
    )
    assert code == cli.EXIT_REFUSED, lines
    assert built == [], "no provider may be built"
    assert snapshot(tmp_path) == before, "nothing may be written"
    return lines[0]


def rewrite(tmp_path, change):
    items = events(tmp_path)
    change(items)
    text = "".join(json.dumps(item) + "\n" for item in items)
    (tmp_path / cli.RECORDS_NAME).write_text(text, encoding="utf-8")


def put(line, **values):
    return lambda items: items[line - 1].update(values)


def drop(line, field):
    return lambda items: items[line - 1].pop(field)


def test_the_untampered_journal_resumes(tmp_path):
    valid_journal(tmp_path)
    resumed = FakeProvider()
    code, _ = run(tmp_path, resumed)
    assert code == cli.EXIT_OK and len(resumed.calls) == 142


@pytest.mark.parametrize(
    "change",
    [
        # event types and schema
        put(1, event="call_begun"),
        drop(1, "event"),
        drop(1, "reserved"),
        drop(2, "charged"),
        drop(2, "answer"),
        put(1, extra=1),
        put(2, position=0),
        put(1, case_id=7),
        put(1, case_id=["single-01"]),
        put(1, variant=None),
        put(1, repeat="1"),
        put(1, repeat=True),
        put(1, at=5),
        put(1, case_id="no-such-case"),
        put(1, repeat=3),
        put(1, variant="v2"),
        # reservations and positions
        put(1, reserved=1),
        put(1, reserved=0),
        put(1, reserved=-5),
        put(1, reserved=10.5),
        put(1, reserved=None),
        put(1, position=5),
        put(1, position="0"),
        # charges
        put(2, charged=0),
        put(2, charged=119),
        put(2, charged=120.0),
        put(2, charged="120"),
        put(2, charged=-120),
        put(2, charged=120),  # the reported usage is below the reservation
        put(4, charged=0),  # a rejected call still counts its reservation
        put(8, charged=0),  # so does a rate-limited one
        # results the provider contract does not allow
        put(2, outcome="done"),
        put(2, outcome=None),
        put(2, answer=None),
        put(2, answer="  "),
        put(2, answer=5),
        put(2, error_code="invalid_response"),
        put(4, answer="text"),
        put(4, error_code=None),
        put(4, error_code=["x"]),
        put(4, usage={"prompt_tokens": 1, "completion_tokens": 1}),
        put(2, usage={"prompt_tokens": 100}),
        put(2, usage={"prompt_tokens": -1, "completion_tokens": 121}),
        put(2, usage={"prompt_tokens": 100.0, "completion_tokens": 20}),
        put(2, usage=[100, 20]),
        put(2, usage=5),
        put(2, likely_truncated=True),
        put(2, likely_truncated=0),
        # transitions
        lambda items: items.pop(0),  # a result without its start
        lambda items: items.insert(2, dict(items[1])),  # two results
        lambda items: items.insert(1, dict(items[0])),  # started twice
        lambda items: items.extend(items[:2]),  # a completed call repeated
        lambda items: items.__delitem__(slice(0, 2)),  # not from the beginning
        lambda items: items.__delitem__(slice(2, 4)),  # a call skipped
        lambda items: items.__setitem__(
            slice(0, 4), items[2:4] + items[0:2]
        ),  # out of order
        lambda items: items.__setitem__(slice(1, 3), [items[2], items[1]]),
        put(2, case_id="single-02"),  # a result for another call
    ],
)
def test_inconsistent_evidence_is_refused(tmp_path, change):
    valid_journal(tmp_path)
    rewrite(tmp_path, change)
    message = assert_refused_untouched(tmp_path)
    assert "damaged or inconsistent" in message and "nothing was changed" in message


@pytest.mark.parametrize(
    "data",
    [
        b"not json\n",
        b"[1]\n",
        b"null\n",
        b"\n",
        b"{}\n",
        b'{"event": "call_started"',
        b"\xff\xfe\n",
        b'{"event": "call_started", "event": "call_finished"}\n',
        b'{"charged": NaN}\n',
    ],
)
def test_corrupt_bytes_are_refused(tmp_path, data):
    valid_journal(tmp_path)
    with (tmp_path / cli.RECORDS_NAME).open("ab") as handle:
        handle.write(data)
    assert_refused_untouched(tmp_path)


def test_the_message_carries_no_file_content(tmp_path):
    valid_journal(tmp_path)
    rewrite(tmp_path, put(1, case_id="SECRET-VALUE"))
    assert "SECRET" not in assert_refused_untouched(tmp_path)


@pytest.mark.parametrize(
    "data",
    [
        b"",
        b"not json",
        b"[]",
        b"{}",
        b'{"identity": 5}',
        b'{"identity": {}}',
        b'{"identity": {"provider": 1}}',
    ],
)
def test_a_damaged_manifest_is_refused(tmp_path, data):
    valid_journal(tmp_path)
    (tmp_path / cli.MANIFEST_NAME).write_bytes(data)
    assert "damaged" in assert_refused_untouched(tmp_path)


def test_records_without_a_manifest_are_refused(tmp_path):
    valid_journal(tmp_path)
    (tmp_path / cli.MANIFEST_NAME).unlink()
    assert "without a manifest" in assert_refused_untouched(tmp_path)


def test_a_different_model_is_refused_without_a_call(tmp_path):
    valid_journal(tmp_path)
    before, provider = snapshot(tmp_path), FakeProvider()
    argv = ["--execute-live", "--out-dir", str(tmp_path), "--max-calls", "160"]
    lines = []
    code = cli.main(
        [*argv, "--max-tokens", "300000", *DAILY],
        provider_factory=lambda: (provider, {**FACTS, "model": "other"}),
        clock=CLOCKS[tmp_path],
        out=lines.append,
    )
    assert code == cli.EXIT_REFUSED and "provider" in lines[0]
    assert provider.calls == [] and provider.closed == 1
    assert snapshot(tmp_path) == before


@pytest.mark.parametrize(("calls", "tokens"), [(3, 300_000), (160, 1)])
def test_evidence_beyond_the_limits_is_inconsistent(tmp_path, calls, tokens):
    valid_journal(tmp_path)
    with pytest.raises(cli.RunRefused, match="beyond the limits"):
        cli.load_journal(
            tmp_path / cli.RECORDS_NAME,
            cli.build_schedule(CASES, 2),
            cli.prepare_all(CASES),
            max_calls=calls,
            max_tokens=tokens,
        )


def test_run_calls_itself_validates_before_calling(tmp_path):
    valid_journal(tmp_path)
    rewrite(tmp_path, put(2, charged=0))
    before, provider = snapshot(tmp_path), FakeProvider()
    with pytest.raises(cli.RunRefused):
        cli.run_calls(
            cli.build_schedule(CASES, 2),
            cli.prepare_all(CASES),
            provider,
            tmp_path / cli.RECORDS_NAME,
            max_calls=160,
            max_tokens=300_000,
            daily_budget=BUDGET,
            clock=CLOCKS[tmp_path],
        )
    assert provider.calls == [] and snapshot(tmp_path) == before


def test_an_interrupted_call_in_the_middle_is_valid_evidence(tmp_path):
    run(tmp_path, FakeProvider(completed("x", USAGE), RuntimeError()))
    run(tmp_path, FakeProvider(rate_limited()))  # starts the call after the lost one
    resumed = FakeProvider()
    code, _ = run(tmp_path, resumed)
    assert code == cli.EXIT_OK and len(resumed.calls) == 142


# ---------- a whole run ----------


def test_full_run_writes_evidence_scores_and_summary(tmp_path):
    provider, clock = FakeProvider(), Clock()
    code, _ = run(tmp_path, provider, clock=clock)
    assert code == cli.EXIT_OK and len(provider.calls) == 144 and provider.closed == 1
    prompts = cli.prepare_all(CASES)
    reserved = [
        cli.reservation(prompts[(c.case_id, c.variant)])
        for c in cli.build_schedule(CASES, 2)
    ]
    seconds, windows = pacing.simulate(reserved, pacing.DEFAULT_TPM_LIMIT, BUDGET)
    assert windows == 1 and len(clock.sleeps) == 143
    assert min(clock.sleeps) >= 14 and round(sum(clock.sleeps)) == seconds
    report = summary(tmp_path)
    assert report["stop_reason"] == "completed" and report["calls_made"] == 144
    assert report["tokens_counted"] == sum(reserved_for(144))
    assert report["calls_not_started"] == 0
    assert report["pairs_complete"] == 72
    assert len((tmp_path / cli.SCORES_NAME).read_text().splitlines()) == 144
    manifest = json.loads((tmp_path / cli.MANIFEST_NAME).read_text())["identity"]
    assert manifest["cases_sha256"] == CASES_HASH and manifest["provider"] == FACTS
    assert manifest["prompt_token_budget"] == {"v1": 3500, "v3": 3846}
    assert not (tmp_path / cli.LOCK_NAME).exists()
    schedule = cli.build_schedule(CASES, 2)
    assert started(tmp_path) == [c.key for c in schedule]
    prompts = cli.prepare_all(CASES)
    for call, (system, user) in zip(schedule, provider.calls, strict=True):
        item = prompts[(call.case_id, call.variant)]
        assert (system, user) == (item.prompt.system_message, item.prompt.user_message)

    # running it again makes no call
    again = FakeProvider()
    code, _ = run(tmp_path, again, clock=clock)
    assert code == cli.EXIT_OK and again.calls == []


def test_time_already_spent_counts_towards_the_interval(tmp_path):
    clock = Clock()

    class Slow(FakeProvider):
        def generate(self, *messages):
            clock.now += 10
            return super().generate(*messages)

    run(tmp_path, Slow(), calls=3, clock=clock)
    assert clock.sleeps == pytest.approx([4, 4], abs=0.01)


def test_changed_messages_block_a_resume_but_changed_scoring_code_does_not(
    tmp_path, monkeypatch
):
    run(tmp_path, FakeProvider(rate_limited()))
    monkeypatch.setattr(cli, "scoring_code_sha256", lambda: {"edited": "yes"})
    code, _ = run(tmp_path, FakeProvider())
    assert code == cli.EXIT_OK
    assert summary(tmp_path)["scoring_code_sha256"] == {"edited": "yes"}

    original = ex.build_prompt

    def edited(question, chunks, **kwargs):
        return original(question + "?", chunks, **kwargs)

    monkeypatch.setattr(ex, "build_prompt", edited)
    provider = FakeProvider()
    code, lines = run(tmp_path, provider)
    assert code == cli.EXIT_REFUSED and provider.calls == []
    assert "messages_sha256" in lines[0]


def test_the_live_factory_builds_the_production_adapter_without_calling_it(monkeypatch):
    from pydantic import SecretStr

    from app.core import chat_readiness
    from app.core.chat_config import ChatSettings
    from app.rag.chat_provider_groq import GroqChatProvider

    settings = ChatSettings(SecretStr("test-not-a-key"), 1000, "test-model")
    monkeypatch.setattr(chat_readiness, "get_ready_chat_settings", lambda: settings)
    provider, facts = cli.live_provider()
    try:
        assert type(provider) is GroqChatProvider
        assert facts == {
            "model": "test-model",
            "temperature": 0.2,
            "reasoning_effort": "low",
        }
    finally:
        provider.close()


# ---------- limits and stops ----------


def test_call_cap_holds_across_sessions(tmp_path):
    first = FakeProvider()
    code, _ = run(tmp_path, first, calls=5)
    assert code == cli.EXIT_STOPPED and len(first.calls) == 5
    assert summary(tmp_path)["stop_reason"] == "call_cap"
    second = FakeProvider()
    run(tmp_path, second, calls=5)
    assert second.calls == [] and summary(tmp_path)["calls_made"] == 5


def test_token_cap_is_checked_before_each_call(tmp_path):
    two = sum(reserved_for(2))
    provider = FakeProvider()
    run(tmp_path, provider, tokens=two - 1)
    assert len(provider.calls) == 1
    report = summary(tmp_path)
    assert report["stop_reason"] == "token_cap"
    # the reservation is counted although the call reported only 120 tokens
    assert report["tokens_counted"] == reserved_for(1)[0]


@pytest.mark.parametrize(
    "reply",
    [rejected(), rate_limited(), uncertain(), unusable(), RuntimeError()],
)
def test_the_token_cap_keeps_every_attempt_across_sessions(tmp_path, reply):
    cap = reserved_for(1)[0] + 100  # no room for a second reservation
    first = FakeProvider(reply)
    run(tmp_path, first, tokens=cap)
    again = FakeProvider()
    run(tmp_path, again, tokens=cap)
    assert len(first.calls) == 1 and again.calls == []
    report = summary(tmp_path)
    assert report["stop_reason"] == "token_cap"
    assert report["tokens_counted"] == reserved_for(1)[0]


def test_a_call_that_does_not_fit_is_never_made(tmp_path):
    provider = FakeProvider()
    code, _ = run(tmp_path, provider, tokens=100)
    assert code == cli.EXIT_STOPPED and provider.calls == []


@pytest.mark.parametrize(
    "result",
    [
        completed("x", USAGE),
        completed("x"),
        unusable(USAGE),
        unusable(),
        uncertain(),
        rejected(),
        rate_limited(),
    ],
)
def test_every_outcome_counts_at_least_its_reservation(tmp_path, result):
    run(tmp_path, FakeProvider(result), calls=1)
    start, finish = events(tmp_path)
    report = summary(tmp_path)
    assert finish["charged"] == start["reserved"] == report["tokens_counted"]
    assert report["pacing"]["reserved_last_24h"] == start["reserved"]
    usage = result.usage
    assert finish["usage"] == (
        None if usage is None else {"prompt_tokens": 100, "completion_tokens": 20}
    )


@pytest.mark.parametrize("result", [completed, unusable])
def test_usage_above_the_reservation_is_counted_instead(tmp_path, result):
    big = ProviderUsage(6000, 1000)
    reply = result("x", big) if result is completed else result(big)
    run(tmp_path, FakeProvider(reply), calls=1)
    assert events(tmp_path)[1]["charged"] == 7000
    assert summary(tmp_path)["tokens_counted"] == 7000


def test_the_first_rate_limit_stops_and_is_retried_later(tmp_path):
    provider = FakeProvider(completed("x", USAGE), rate_limited(1000))
    code, _ = run(tmp_path, provider)
    assert code == cli.EXIT_STOPPED and len(provider.calls) == 2
    assert summary(tmp_path)["stop_reason"] == "rate_limited"
    limited = started(tmp_path)[1]
    CLOCKS[tmp_path].now += 1  # the retry-after has passed
    resumed = FakeProvider()
    code, _ = run(tmp_path, resumed)
    assert code == cli.EXIT_OK and len(resumed.calls) == 143
    assert started(tmp_path)[2] == limited
    report = summary(tmp_path)
    assert report["calls_made"] == 145 and report["pairs_complete"] == 72


def test_a_cap_with_no_room_for_a_retry_leaves_the_run_short(tmp_path):
    run(tmp_path, FakeProvider(rate_limited()), calls=144)
    resumed = FakeProvider()
    code, _ = run(tmp_path, resumed, calls=144)
    assert code == cli.EXIT_STOPPED and len(resumed.calls) == 143
    assert summary(tmp_path)["stop_reason"] == "call_cap"


def test_retries_still_count_against_the_call_cap(tmp_path):
    run(tmp_path, FakeProvider(rate_limited()), calls=2)
    resumed = FakeProvider()
    run(tmp_path, resumed, calls=2)
    assert len(resumed.calls) == 1


def test_three_consecutive_failures_stop_the_run(tmp_path):
    provider = FakeProvider(
        unusable(USAGE),
        unusable(USAGE),
        completed("x", USAGE),
        rejected(),
        uncertain(),
        unusable(USAGE),
    )
    code, _ = run(tmp_path, provider)
    assert code == cli.EXIT_STOPPED and len(provider.calls) == 6
    assert summary(tmp_path)["stop_reason"] == "consecutive_failures"


def test_resume_repeats_only_calls_that_generated_nothing(tmp_path):
    provider = FakeProvider(unusable(USAGE), rejected(), uncertain())
    run(tmp_path, provider)
    first = started(tmp_path)
    assert len(first) == 3
    resumed = FakeProvider()
    run(tmp_path, resumed)
    later = started(tmp_path)[3:]
    assert first[1] in later and first[0] not in later and first[2] not in later


def test_a_rejection_that_is_not_retried_yet_ends_incomplete(tmp_path):
    code, _ = run(tmp_path, FakeProvider(rejected()))
    assert code == cli.EXIT_STOPPED
    assert summary(tmp_path)["stop_reason"] == "incomplete"


def test_likely_truncation_is_recorded(tmp_path):
    full = ProviderUsage(100, cli.MAX_COMPLETION_TOKENS)
    run(tmp_path, FakeProvider(unusable(full), unusable(USAGE)), calls=2)
    flags = [e["likely_truncated"] for e in events(tmp_path) if "charged" in e]
    assert flags == [True, False]


def test_a_provider_exception_is_charged_and_never_repeated(tmp_path):
    code, lines = run(tmp_path, FakeProvider(RuntimeError("SECRET")))
    assert code == cli.EXIT_STOPPED and "SECRET" not in "".join(lines)
    report = summary(tmp_path)
    assert report["stop_reason"] == "error: RuntimeError"
    assert report["tokens_counted"] == events(tmp_path)[0]["reserved"]
    assert not (tmp_path / cli.LOCK_NAME).exists()
    resumed = FakeProvider()
    run(tmp_path, resumed)
    assert len(resumed.calls) == 143
    rows = (tmp_path / cli.SCORES_NAME).read_text().splitlines()
    assert json.loads(rows[0])["outcome"] == cli.INTERRUPTED


def test_ctrl_c_releases_the_lock_and_keeps_the_evidence(tmp_path):
    with pytest.raises(KeyboardInterrupt):
        run(tmp_path, FakeProvider(completed("x", USAGE), KeyboardInterrupt()))
    assert not (tmp_path / cli.LOCK_NAME).exists()
    assert [e["event"] for e in events(tmp_path)] == [
        "call_started",
        "call_finished",
        "call_started",
    ]


def test_hindi_and_any_unicode_survive_the_evidence_file(tmp_path):
    answer = "डॉ. मीरा सेन  [1]"
    run(tmp_path, FakeProvider(completed(answer, USAGE)), calls=1)
    assert events(tmp_path)[1]["answer"] == answer


# ---------- pacing: pure functions ----------


def test_timestamps_round_trip_in_utc():
    ms = 1_796_364_000_007
    assert pacing.format_time(ms).endswith(".007Z")
    assert pacing.parse_time(pacing.format_time(ms)) == ms
    assert pacing.parse_time("1970-01-01T00:00:01.500Z") == 1500


BAD_TIMES = [
    None,
    5,
    "",
    "2026-12-04T11:00:00Z",  # no milliseconds
    "2026-12-04T11:00:00.000",  # no timezone
    "2026-12-04T11:00:00.000+05:30",
    "2026-12-04T11:00:00.000+00:00",
    "2026-12-04 11:00:00.000Z",
    "2026-13-04T11:00:00.000Z",
    "2026-02-30T11:00:00.000Z",
    "2026-12-04T24:00:00.000Z",
    "2026-12-04T11:00:00.000Z ",
    "2026-12-04T11:00:00.000000Z",
]


@pytest.mark.parametrize("value", BAD_TIMES)
def test_other_timestamp_forms_are_rejected(value):
    with pytest.raises(ValueError):
        pacing.parse_time(value)


@pytest.mark.parametrize(
    ("ledger", "now", "reserved", "wait"),
    [
        ([], 0, 100, 0),
        ([[0, 100]], 0, 100, 14_000),  # the minimum interval
        ([[0, 100]], 13_999, 100, 1),
        ([[0, 100]], 14_000, 100, 0),
        ([[0, 900]], 14_000, 100, 0),  # exactly at the limit
        ([[0, 900]], 14_000, 101, 46_000),  # until the first call is 60 s old
        ([[0, 500], [20_000, 500]], 34_000, 400, 26_000),
        ([[0, 500], [20_000, 500]], 34_000, 600, 46_000),  # both must expire
        ([[0, 1000]], 60_000, 1000, 0),
    ],
)
def test_wait_before_a_call(ledger, now, reserved, wait):
    assert pacing.wait_ms(ledger, now, reserved, 1000) == wait


def test_a_call_larger_than_the_limit_can_never_start():
    with pytest.raises(ValueError):
        pacing.wait_ms([], 0, 1001, 1000)
    assert pacing.simulate([1001], 1000, 5000) is None
    assert pacing.simulate([900], 1000, 800) is None


def test_the_ledger_keeps_the_reservation_unless_usage_was_higher():
    ledger = [[0, 1000]]
    pacing.settle(ledger, 0)
    pacing.settle(ledger, 200)
    assert ledger == [[0, 1000]]
    pacing.settle(ledger, 1500)
    assert ledger == [[0, 1500]]
    assert pacing.used(ledger, pacing.DAY_MS - 1, pacing.DAY_MS) == 1500
    assert pacing.used(ledger, pacing.DAY_MS, pacing.DAY_MS) == 0


def test_simulation_counts_waits_and_daily_windows():
    assert pacing.simulate([600, 600, 600], 1000, 10_000) == (120, 1)
    assert pacing.simulate([600, 600, 600], 8000, 1200) == (14, 2)


# ---------- pacing in a run ----------


def starts(tmp_path):
    return [e for e in events(tmp_path) if e["event"] == "call_started"]


def at(event):
    return pacing.parse_time(event["at"])


def assert_within_limits(tmp_path, tpm):
    ledger = []
    for event in events(tmp_path):
        if event["event"] == "call_started":
            now = at(event)
            if ledger:
                assert now - ledger[-1][0] >= 14_000
            assert pacing.used(ledger, now, 60_000) + event["reserved"] <= tpm
            ledger.append([now, event["reserved"]])
        else:
            pacing.settle(ledger, event["charged"])


@pytest.mark.parametrize("tpm", [4500, 7200, 8000])
def test_no_rolling_minute_exceeds_the_limit(tmp_path, tpm):
    code, _ = run(tmp_path, FakeProvider(), "--tpm-limit", str(tpm))
    assert code == cli.EXIT_OK and len(starts(tmp_path)) == 144
    assert_within_limits(tmp_path, tpm)


def test_usage_above_the_reservation_delays_the_next_call(tmp_path):
    clock = Clock()
    run(tmp_path, FakeProvider(completed("x", ProviderUsage(6000, 1000))), calls=2,
        clock=clock)  # fmt: skip
    assert clock.sleeps == pytest.approx([60], abs=0.01)


def test_the_reservation_is_on_disk_before_the_call(tmp_path):
    seen = []

    class Looking(FakeProvider):
        def generate(self, *messages):
            seen.append(events(tmp_path)[-1])
            return super().generate(*messages)

    run(tmp_path, Looking(), calls=2)
    assert [e["event"] for e in seen] == ["call_started"] * 2
    assert all(e["reserved"] > 1024 for e in seen)


@pytest.mark.parametrize(
    ("extra", "daily"),
    [
        ([], None),
        ([], 0),
        (["--tpm-limit", "0"], BUDGET),
        (["--tpm-limit", "8001"], BUDGET),
        (["--tpm-limit", "4000"], BUDGET),  # a budget case reserves more
    ],
)
def test_unusable_pacing_settings_are_refused_before_a_provider(tmp_path, extra, daily):
    argv = ["--execute-live", "--out-dir", str(tmp_path), "--max-calls", "160"]
    argv += ["--max-tokens", "300000", *extra]
    if daily is not None:
        argv += ["--daily-budget", str(daily)]
    built, lines = [], []
    code = cli.main(argv, provider_factory=lambda: built.append(1), out=lines.append)
    assert code == cli.EXIT_REFUSED and built == [], lines
    assert list(tmp_path.iterdir()) == []


def test_the_daily_budget_stops_before_it_would_be_exceeded(tmp_path):
    daily = sum(reserved_for(3)) - 1
    provider = FakeProvider()
    code, lines = run(tmp_path, provider, daily=daily)
    assert code == cli.EXIT_STOPPED and len(provider.calls) == 2
    report = summary(tmp_path)
    assert report["stop_reason"] == "daily_budget"
    # reservations are counted, not the 120 tokens each call reported
    assert report["pacing"]["reserved_last_24h"] == sum(reserved_for(2))
    assert report["tokens_counted"] == sum(reserved_for(2))
    assert any("reserved in the last 24 hours" in line for line in lines)


def test_a_restart_cannot_reset_the_daily_budget(tmp_path):
    daily = sum(reserved_for(2))
    run(tmp_path, FakeProvider(), daily=daily)
    clock = CLOCKS[tmp_path]
    first = at(starts(tmp_path)[0])
    clock.now = (first + pacing.DAY_MS - 1) / 1000 - 0.001
    again = FakeProvider()
    run(tmp_path, again, daily=daily)
    assert again.calls == [] and summary(tmp_path)["stop_reason"] == "daily_budget"
    clock.now += 3600  # both earlier reservations are now more than 24 hours old
    later = FakeProvider()
    run(tmp_path, later, daily=daily)
    assert later.calls and started(tmp_path)[2] == cli.build_schedule(CASES, 2)[2].key
    assert_within_limits(tmp_path, pacing.DEFAULT_TPM_LIMIT)


@pytest.mark.parametrize(
    "reply",
    [rejected(), rate_limited(), uncertain(), unusable(USAGE), RuntimeError()],
)
def test_every_attempt_counts_against_the_daily_budget(tmp_path, reply):
    daily = reserved_for(1)[0] + 100
    first = FakeProvider(reply)
    run(tmp_path, first, daily=daily)
    assert len(first.calls) == 1
    again = FakeProvider()
    run(tmp_path, again, daily=daily)
    assert again.calls == [] and summary(tmp_path)["stop_reason"] == "daily_budget"


def two_calls(tmp_path, tpm_limit):
    """``run_calls`` over the first two planned calls, on a fake clock."""
    schedule = cli.build_schedule(CASES, 2)[:2]
    clock = Clock()
    prompts = cli.prepare_all(CASES)

    def session(provider):
        return cli.run_calls(
            schedule,
            prompts,
            provider,
            tmp_path / cli.RECORDS_NAME,
            max_calls=10,
            max_tokens=300_000,
            daily_budget=BUDGET,
            tpm_limit=tpm_limit,
            clock=clock,
            sleep=clock.sleep,
        )

    return session, clock


@pytest.mark.parametrize("failure", [RuntimeError, KeyboardInterrupt])
def test_an_interrupted_reservation_stays_in_the_minute_window(tmp_path, failure):
    session, clock = two_calls(tmp_path, sum(reserved_for(2)) - 1)
    with pytest.raises(failure):
        session(FakeProvider(failure()))
    clock.now += 20
    session(FakeProvider())
    # the second call waits until the lost one is a minute old
    assert clock.sleeps == pytest.approx([40], abs=0.01)


def test_an_uncertain_reservation_stays_in_the_minute_window(tmp_path):
    session, clock = two_calls(tmp_path, sum(reserved_for(2)) - 1)
    session(FakeProvider(uncertain()))
    assert clock.sleeps == pytest.approx([60], abs=0.01)


def test_a_rate_limited_reservation_stays_in_the_minute_window(tmp_path):
    session, clock = two_calls(tmp_path, 2 * reserved_for(1)[0] - 1)
    assert session(FakeProvider(rate_limited())) == "rate_limited"
    clock.now += 20
    session(FakeProvider())
    # even the retry of the refused call has to wait for it
    assert clock.sleeps[0] == pytest.approx(40, abs=0.01)


def test_a_resume_waits_for_the_rolling_minute(tmp_path):
    run(tmp_path, FakeProvider(rate_limited()))
    clock = CLOCKS[tmp_path]
    clock.now += 5
    clock.sleeps.clear()
    run(tmp_path, FakeProvider())
    assert clock.sleeps[0] == pytest.approx(9, abs=0.01)


# ---------- HTTP 429 ----------


def test_retry_after_is_recorded_printed_and_not_retried(tmp_path):
    provider = FakeProvider(rate_limited(12_500))
    code, lines = run(tmp_path, provider)
    assert code == cli.EXIT_STOPPED and len(provider.calls) == 1
    assert events(tmp_path)[-1]["retry_after_ms"] == 12_500
    assert summary(tmp_path)["pacing"]["retry_after_ms"] == 12_500
    assert "retry-after: 12.5 s; resume after that" in lines


def test_resuming_too_early_makes_no_call(tmp_path):
    run(tmp_path, FakeProvider(rate_limited(15_000)))
    clock = CLOCKS[tmp_path]
    clock.now += 14.9
    before = (tmp_path / cli.RECORDS_NAME).read_bytes()
    early = FakeProvider()
    code, lines = run(tmp_path, early)
    assert code == cli.EXIT_STOPPED and early.calls == []
    assert summary(tmp_path)["stop_reason"] == "retry_after_pending"
    assert (tmp_path / cli.RECORDS_NAME).read_bytes() == before
    assert any(line.startswith("retry-after: 15.0 s") for line in lines)
    clock.now += 0.2
    late = FakeProvider()
    run(tmp_path, late)
    assert len(late.calls) == 144


def test_an_unknown_retry_after_is_said_to_be_unknown(tmp_path):
    _, lines = run(tmp_path, FakeProvider(rate_limited()))
    assert events(tmp_path)[-1]["retry_after_ms"] is None
    assert any(line.startswith("retry-after: unknown") for line in lines)


@pytest.mark.parametrize(
    ("header", "expected"),
    [("3", 3000), ("15", 15_000), ("16", None), ("3600", None), (None, None)],
)
def test_what_the_existing_adapter_reports_for_retry_after(header, expected):
    """Unchanged production behaviour: above 15 seconds the value is discarded."""
    import groq
    import httpx

    from app.rag.chat_provider_groq import classify_exception

    response = httpx.Response(
        429,
        headers={} if header is None else {"retry-after": header},
        request=httpx.Request("POST", "http://example.invalid"),
    )
    error = groq.RateLimitError("limited", response=response, body=None)
    assert classify_exception(error).retry_after_ms == expected


# ---------- journal: time and pacing evidence ----------


@pytest.mark.parametrize(
    "change",
    [
        *[put(1, at=value) for value in BAD_TIMES],
        *[put(2, at=value) for value in BAD_TIMES[:3]],
        drop(1, "at"),
        drop(2, "at"),
        drop(1, "tpm_limit"),
        drop(1, "daily_budget"),
        drop(2, "retry_after_ms"),
        put(1, tpm_limit=None),
        put(1, tpm_limit=True),
        put(1, tpm_limit=0),
        put(1, tpm_limit=8001),
        put(1, tpm_limit=1000),  # smaller than this call's own reservation
        put(1, daily_budget=1),
        put(1, daily_budget="9"),
        put(3, daily_budget=2000),  # no room next to the first call
        put(3, tpm_limit=2000),
        put(2, retry_after_ms=5),  # completed
        put(4, retry_after_ms=5),  # rejected
        put(8, retry_after_ms=-1),
        put(8, retry_after_ms=15_001),
        put(8, retry_after_ms=1.5),
        put(8, retry_after_ms=True),
        # ordering in time
        put(2, at="2000-01-01T00:00:00.000Z"),  # before its start
        put(3, at="2000-01-01T00:00:00.000Z"),
        lambda items: (
            items[2].update(at=items[0]["at"]) or items[1].update(at=items[0]["at"])
        ),  # less than 14 s apart
        lambda items: items.insert(1, dict(items[1])),  # duplicate event
        lambda items: items.append(dict(items[-1])),
    ],
)
def test_inconsistent_time_or_pacing_evidence_is_refused(tmp_path, change):
    valid_journal(tmp_path)
    rewrite(tmp_path, change)
    assert "damaged or inconsistent" in assert_refused_untouched(tmp_path)


def test_a_clock_behind_the_journal_is_refused(tmp_path):
    valid_journal(tmp_path)
    CLOCKS[tmp_path].now -= 3600
    assert "clock" in assert_refused_untouched(tmp_path)


# ---------- dry run estimate ----------


@pytest.mark.parametrize(
    ("daily", "windows"), [([], 2), (["--daily-budget", "300000"], 1)]
)
def test_the_dry_run_reports_pacing_and_daily_windows(daily, windows):
    lines = []
    assert cli.main(daily, provider_factory=None, out=lines.append) == cli.EXIT_OK
    text = "\n".join(lines)
    assert f"24-hour budget windows needed: {windows}" in text
    assert "7200 tokens per rolling minute" in text
