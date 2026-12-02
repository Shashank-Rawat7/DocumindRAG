"""R5.3.4 Stage B: the contextualization step and its three-way decision.

Most tests replace the session, the history read and every accounting function with fakes.
The transaction-lifecycle tests instead run the real read and accounting functions on a real,
unbound SQLAlchemy ``Session`` whose statements are answered from a script. The provider is
always scripted: no database is read or written and no provider is called. Planning and
interpretation are the real R5.1 functions. Nothing here shows what a statement does to
stored rows, charges, fences or concurrent workers. (Run under conftest, its autouse
fixtures still reset and clean a test database.)
"""

import ast
import dataclasses
import itertools
import logging
from datetime import UTC, datetime
from pathlib import Path
from types import SimpleNamespace

import pytest
from pydantic import SecretStr
from sqlalchemy import event, literal, select
from sqlalchemy.exc import InvalidRequestError, OperationalError
from sqlalchemy.orm import Session

from app.core import chat_config
from app.rag import chat_contextualization_step as step_module
from app.rag import chat_contextualize
from app.rag import chat_error_codes as codes
from app.rag.chat_attempt_lifecycle import TransitionOutcome
from app.rag.chat_attempt_start import RewriteStartOutcome, RewriteStartResult
from app.rag.chat_contextualization_step import (
    ContextAction,
    ContextDecision,
    ContextReason,
    ContextualizationStep,
    StopKind,
)
from app.rag.chat_contextualize import (
    MAX_REWRITE_COMPLETION_TOKENS,
    REWRITE_SYSTEM_PROMPT,
    ContextStatus,
    Contextualization,
    plan_rewrite,
)
from app.rag.chat_history import HistoryIntegrityError, HistoryTurn
from app.rag.chat_provider import (
    ProviderResult,
    ProviderUsage,
    completed,
    rate_limited,
    rejected,
    uncertain,
    unusable,
)
from app.rag.chat_request_finalization import RequestResult, get_request_result

OWNER_ID = 7
REQUEST_ID = 31337
CONVERSATION_ID = 987654321
ATTEMPT_ID = 55
DAILY_LIMIT = 100_000
# Every text that must never reach a repr or a log carries this marker.
MARK = "SENTINEL"
QUESTION = f"What are its {MARK}-question disadvantages?"
EARLIER = f"What is the {MARK}-history architecture?"
REWRITE = f"What are the disadvantages of the {MARK}-rewrite architecture?"
TURNS = (HistoryTurn(1, 2, 1, EARLIER, f"{MARK}-answer"),)
APP_DIR = Path(__file__).resolve().parent.parent / "app"

STARTED = RewriteStartResult(
    RewriteStartOutcome.STARTED, attempt_id=ATTEMPT_ID, attempt_number=1, used_tokens=0
)
STORED = RequestResult("in_progress", CONVERSATION_ID, 2, None, None)
APPLIED = TransitionOutcome.APPLIED
NOT_APPLIED = [member for member in TransitionOutcome if member is not APPLIED]

TO_PROVIDER = [
    "get_request_result",
    "begin",
    "load_recent_turns",
    "commit",
    "start_rewrite_attempt",
    "mark_llm_started",
    "provider",
]
TO_MARK = TO_PROVIDER[:-1]  # up to and including the start marker
TO_RESERVE = TO_PROVIDER[:4]  # up to the history commit, before the reservation


class Boom(Exception):
    """An exception whose message must never be logged."""


def db_error():
    return OperationalError(f"{MARK}-statement", {}, Exception(f"{MARK}-driver"))


@dataclasses.dataclass
class Behaviour:
    """What one fake does: return ``value`` or raise ``error``; maybe leave a transaction."""

    value: object = None
    error: BaseException | None = None
    leave_open: bool = False


class FakeSession:
    def __init__(self, events):
        self.events = events
        self.open = False
        self.begin_error = None
        self.commit_error = None
        self.rollback_error = None

    def in_transaction(self):
        return self.open

    def begin(self):
        self.events.append("begin")
        assert not self.open, "a transaction was already open"
        if self.begin_error is not None:
            raise self.begin_error
        self.open = True

    def commit(self):
        self.events.append("commit")
        if self.commit_error is not None:
            raise self.commit_error
        self.open = False

    def rollback(self):
        self.events.append("rollback")
        if self.rollback_error is not None:
            raise self.rollback_error
        self.open = False


class Harness:
    """A step whose database, accounting and provider are recorded fakes."""

    def __init__(self, monkeypatch):
        self.events = []
        self.calls = {}
        self.db = FakeSession(self.events)
        self.fakes = {
            "get_request_result": Behaviour(STORED),
            "load_recent_turns": Behaviour(TURNS),
            "start_rewrite_attempt": Behaviour(STARTED),
            "mark_llm_started": Behaviour(APPLIED),
            "fail_before_call": Behaviour(APPLIED),
            "settle_rewrite": Behaviour(APPLIED),
            "settle_rewrite_raised": Behaviour(APPLIED),
            "provider": Behaviour(completed(REWRITE, ProviderUsage(10, 5))),
        }
        for name in self.fakes:
            if name != "provider":
                monkeypatch.setattr(step_module, name, self._fake(name))
        monkeypatch.setattr(chat_config, "CONTEXTUALIZATION_ACTIVATION_APPROVED", True)
        settings = chat_config.ChatSettings(
            SecretStr("test-key"), DAILY_LIMIT, "test-model", True
        )
        provider = SimpleNamespace(rewrite=self._fake("provider"))
        self.step = ContextualizationStep(provider, settings)

    def _fake(self, name):
        def fake(*args, **kwargs):
            self.events.append(name)
            self.calls.setdefault(name, []).append(
                SimpleNamespace(args=args, kwargs=kwargs, open=self.db.open)
            )
            behaviour = self.fakes[name]
            if behaviour.leave_open:
                self.db.open = True
            if behaviour.error is not None:
                raise behaviour.error
            return behaviour.value

        return fake

    def set(self, name, value=None, *, error=None, leave_open=False):
        self.fakes[name] = Behaviour(value, error, leave_open)

    def run(self, question=QUESTION):
        decision = self.step(
            self.db, owner_id=OWNER_ID, request_id=REQUEST_ID, question=question
        )
        assert len(self.calls.get("provider", [])) <= 1
        assert not any(call.open for call in self.calls.get("provider", []))
        if decision.action is not ContextAction.STOP:
            assert not self.db.open
        return decision


@pytest.fixture
def h(monkeypatch):
    return Harness(monkeypatch)


def assert_original(decision, reason, question=QUESTION):
    assert decision.action is ContextAction.USE_ORIGINAL
    assert decision.reason is reason
    assert decision.query is question
    assert decision.rewrite is None and decision.stop_kind is None


def assert_stop(decision, reason, kind=StopKind.HALTED):
    assert decision.action is ContextAction.STOP
    assert decision.reason is reason
    assert decision.stop_kind is kind
    assert decision.query is None
    assert decision.original_question is None and decision.rewrite is None


# ---------- construction of the step ----------


def settings_for(monkeypatch, enabled):
    monkeypatch.setattr(chat_config, "CONTEXTUALIZATION_ACTIVATION_APPROVED", True)
    built = chat_config.ChatSettings(SecretStr("k"), DAILY_LIMIT, "m", enabled)
    monkeypatch.undo()
    return built


@pytest.mark.parametrize("enabled", [True, False])
def test_the_step_cannot_be_built_in_this_build(monkeypatch, enabled):
    settings = settings_for(monkeypatch, enabled)
    assert chat_config.CONTEXTUALIZATION_ACTIVATION_APPROVED is False
    with pytest.raises(chat_config.ChatConfigError, match="not approved"):
        ContextualizationStep(SimpleNamespace(), settings)


@pytest.mark.parametrize("approval", [False, None, 1, "true"])
def test_only_the_exact_approval_value_unlocks_it(monkeypatch, approval):
    settings = settings_for(monkeypatch, True)
    monkeypatch.setattr(chat_config, "CONTEXTUALIZATION_ACTIVATION_APPROVED", approval)
    with pytest.raises(chat_config.ChatConfigError, match="not approved"):
        ContextualizationStep(SimpleNamespace(), settings)


@pytest.mark.parametrize(
    "settings",
    [None, SimpleNamespace(contextualization_enabled=True), "disabled"],
)
def test_it_needs_real_enabled_settings(monkeypatch, settings):
    if settings == "disabled":
        settings = settings_for(monkeypatch, False)
    monkeypatch.setattr(chat_config, "CONTEXTUALIZATION_ACTIVATION_APPROVED", True)
    with pytest.raises(chat_config.ChatConfigError, match="not enabled"):
        ContextualizationStep(SimpleNamespace(), settings)


@pytest.mark.parametrize("question", [None, 5, b"bytes", ["a question"]])
def test_a_non_str_question_is_refused_before_anything_runs(h, question):
    with pytest.raises(TypeError):
        h.run(question)
    assert h.events == []


# ---------- the successful path ----------


def test_an_accepted_rewrite_and_the_exact_call_order(h):
    decision = h.run()
    assert decision.action is ContextAction.USE_REWRITE
    assert decision.reason is ContextReason.REWRITE_ACCEPTED
    assert decision.query == REWRITE
    assert decision.rewrite.original_question == QUESTION
    assert decision.original_question is None and decision.stop_kind is None
    assert h.events == [*TO_PROVIDER, "settle_rewrite"]
    assert not h.db.open


def test_each_dependency_receives_the_right_arguments(h):
    result = h.fakes["provider"].value
    h.run()
    plan = plan_rewrite(QUESTION, TURNS, conversation_id=CONVERSATION_ID)
    call = {name: made[0] for name, made in h.calls.items()}
    assert call["get_request_result"].args == (h.db, OWNER_ID, REQUEST_ID)
    assert call["load_recent_turns"].args == (h.db,)
    assert call["load_recent_turns"].kwargs == {
        "owner_id": OWNER_ID,
        "conversation_id": CONVERSATION_ID,
    }
    assert call["load_recent_turns"].open  # read inside its own transaction
    assert call["start_rewrite_attempt"].args == (h.db, OWNER_ID, REQUEST_ID)
    assert call["start_rewrite_attempt"].kwargs == {
        "reserved_tokens": plan.reservation_tokens,
        "daily_limit_tokens": DAILY_LIMIT,
        "lease_seconds": chat_config.LEASE_SECONDS,
    }
    assert not call["start_rewrite_attempt"].open
    assert call["mark_llm_started"].args == (h.db, ATTEMPT_ID)
    assert call["provider"].args == (REWRITE_SYSTEM_PROMPT, plan.user_message)
    assert call["provider"].kwargs == {
        "max_completion_tokens": MAX_REWRITE_COMPLETION_TOKENS
    }
    assert call["settle_rewrite"].args == (h.db, ATTEMPT_ID, result)


# ---------- the request row ----------


def test_a_missing_request_stops_as_not_found(h):
    h.set("get_request_result", None)
    assert_stop(h.run(), ContextReason.REQUEST_NOT_FOUND, StopKind.NOT_FOUND)
    assert h.events == ["get_request_result"]


@pytest.mark.parametrize("leave_open", [False, True])
@pytest.mark.parametrize("error", [Boom(MARK), db_error()])
def test_a_failing_request_lookup_halts(h, error, leave_open):
    h.set("get_request_result", error=error, leave_open=leave_open)
    assert_stop(h.run(), ContextReason.REQUEST_LOOKUP_FAILED)
    assert h.events == ["get_request_result", *(["rollback"] if leave_open else [])]
    assert not h.db.open


@pytest.mark.parametrize("value", ["in_progress", SimpleNamespace(conversation_id=1)])
def test_an_unrecognized_request_result_halts(h, value):
    h.set("get_request_result", value)
    assert_stop(h.run(), ContextReason.REQUEST_LOOKUP_FAILED)
    assert h.events == ["get_request_result"]


def test_a_request_without_a_conversation_uses_the_original(h):
    h.set("get_request_result", RequestResult("in_progress", None, None, None, None))
    assert_original(h.run(), ContextReason.NO_CONVERSATION)
    assert h.events == ["get_request_result"]


# ---------- history and planning ----------


@pytest.mark.parametrize(
    ("turns", "question", "status"),
    [
        (None, QUESTION, ContextStatus.NO_HISTORY),
        ((), QUESTION, ContextStatus.NO_HISTORY),
        (
            (HistoryTurn(1, 2, 1, "q" * 9000, "a"),),
            QUESTION,
            ContextStatus.HISTORY_OVER_BUDGET,
        ),
        (TURNS, "x " * 4000, ContextStatus.PROMPT_OVER_BUDGET),
        (TURNS, "   ", ContextStatus.QUESTION_UNUSABLE),
    ],
)
def test_a_planning_fallback_reserves_nothing(h, caplog, turns, question, status):
    h.set("load_recent_turns", turns)
    with caplog.at_level(logging.INFO, logger=step_module.__name__):
        assert_original(h.run(question), ContextReason.PLAN_FALLBACK, question)
    assert h.events == TO_RESERVE
    assert caplog.messages == [
        f"contextualization decision: request_id={REQUEST_ID} outcome={status.name}"
    ]


@pytest.mark.parametrize(
    "error",
    [HistoryIntegrityError(CONVERSATION_ID, MARK, 1), db_error()],
    ids=["history", "database"],
)
def test_a_history_read_error_is_rolled_back_and_uses_the_original(h, error):
    h.set("load_recent_turns", error=error)
    assert_original(h.run(), ContextReason.HISTORY_UNAVAILABLE)
    assert h.events == ["get_request_result", "begin", "load_recent_turns", "rollback"]
    assert not h.db.open


def test_a_failing_begin_uses_the_original(h):
    h.db.begin_error = db_error()
    assert_original(h.run(), ContextReason.HISTORY_UNAVAILABLE)
    assert h.events == ["get_request_result", "begin"]


def test_a_failing_commit_is_rolled_back_and_uses_the_original(h):
    h.db.commit_error = db_error()
    assert_original(h.run(), ContextReason.HISTORY_UNAVAILABLE)
    assert h.events == [*TO_RESERVE, "rollback"]
    assert not h.db.open


@pytest.mark.parametrize(
    "turns", [("not a turn",), "not a sequence"], ids=["item", "container"]
)
def test_unusable_history_is_handled_without_the_r5_1_error_log(h, monkeypatch, turns):
    def forbidden(*args, **kwargs):
        raise AssertionError("history_failure logs the conversation id")

    monkeypatch.setattr(chat_contextualize, "history_failure", forbidden)
    h.set("load_recent_turns", turns)
    assert_original(h.run(), ContextReason.HISTORY_UNAVAILABLE)
    assert h.events == TO_RESERVE  # committed first, so nothing is left to roll back


def test_an_unexpected_history_error_halts(h):
    h.set("load_recent_turns", error=Boom(MARK))
    assert_stop(h.run(), ContextReason.UNEXPECTED_ERROR)
    assert h.events == ["get_request_result", "begin", "load_recent_turns", "rollback"]


@pytest.mark.parametrize(
    "plan",
    [
        None,
        "a plan",
        SimpleNamespace(reservation_tokens=10),
        Contextualization(ContextStatus.REWRITTEN, QUESTION, REWRITE),
    ],
    ids=["none", "str", "lookalike", "rewritten-before-any-call"],
)
def test_an_unrecognized_plan_halts(h, monkeypatch, plan):
    monkeypatch.setattr(step_module, "plan_rewrite", lambda *a, **k: plan)
    assert_stop(h.run(), ContextReason.UNEXPECTED_ERROR)
    assert h.events == TO_RESERVE


def test_a_raising_planner_halts(h, monkeypatch):
    def broken(*args, **kwargs):
        raise Boom(MARK)

    monkeypatch.setattr(step_module, "plan_rewrite", broken)
    assert_stop(h.run(), ContextReason.UNEXPECTED_ERROR)
    assert h.events == TO_RESERVE


# ---------- reservation ----------

HALTED = (ContextAction.STOP, StopKind.HALTED)
RESERVATION_TABLE = {
    "QUOTA_EXCEEDED": (ContextAction.USE_ORIGINAL, None),
    "REWRITE_ALREADY_ATTEMPTED": (ContextAction.USE_ORIGINAL, None),
    "GENERATION_ALREADY_PRESENT": (ContextAction.USE_ORIGINAL, None),
    "REQUEST_CEILING_EXCEEDED": HALTED,
    "ATTEMPT_ALREADY_RUNNING": (ContextAction.STOP, StopKind.RUNNING_ELSEWHERE),
    "REQUEST_NOT_IN_PROGRESS": (ContextAction.STOP, StopKind.FINALIZED),
    "REQUEST_NOT_FOUND": (ContextAction.STOP, StopKind.NOT_FOUND),
}


def test_the_reservation_table_covers_every_current_outcome():
    assert {m.name for m in RewriteStartOutcome} == {"STARTED", *RESERVATION_TABLE}


@pytest.mark.parametrize("name", sorted(RESERVATION_TABLE))
def test_every_reservation_refusal(h, name):
    h.set("start_rewrite_attempt", RewriteStartResult(RewriteStartOutcome[name]))
    decision = h.run()
    assert (decision.action, decision.stop_kind) == RESERVATION_TABLE[name]
    assert decision.reason.name == name
    assert decision.query == (
        QUESTION if decision.action is ContextAction.USE_ORIGINAL else None
    )
    assert h.events == [*TO_RESERVE, "start_rewrite_attempt"]


@pytest.mark.parametrize(
    "outcome", [m for m in RewriteStartOutcome if m is not RewriteStartOutcome.STARTED]
)
def test_an_outcome_without_a_rule_halts(h, monkeypatch, outcome):
    # What a member added to the enum later would look like to the step.
    monkeypatch.delitem(step_module._RESERVATION_REFUSALS, outcome)
    h.set("start_rewrite_attempt", RewriteStartResult(outcome))
    assert_stop(h.run(), ContextReason.RESERVATION_UNRECOGNIZED)
    assert h.events == [*TO_RESERVE, "start_rewrite_attempt"]


@pytest.mark.parametrize(
    "value",
    [
        None,
        RewriteStartOutcome.STARTED,
        SimpleNamespace(outcome=RewriteStartOutcome.STARTED, attempt_id=ATTEMPT_ID),
        RewriteStartResult("started", attempt_id=ATTEMPT_ID),
        RewriteStartResult("quota_exceeded"),
        RewriteStartResult("a_new_outcome"),
        RewriteStartResult(None),
    ],
    ids=["none", "bare", "lookalike", "str-started", "str-quota", "new", "no-outcome"],
)
def test_an_unrecognized_reservation_result_halts(h, value):
    h.set("start_rewrite_attempt", value)
    assert_stop(h.run(), ContextReason.RESERVATION_UNRECOGNIZED)
    assert h.events == [*TO_RESERVE, "start_rewrite_attempt"]


@pytest.mark.parametrize("leave_open", [False, True])
@pytest.mark.parametrize("error", [Boom(MARK), db_error()])
def test_a_failing_reservation_halts(h, error, leave_open):
    h.set("start_rewrite_attempt", error=error, leave_open=leave_open)
    assert_stop(h.run(), ContextReason.RESERVATION_FAILED)
    tail = ["rollback"] if leave_open else []
    assert h.events == [*TO_RESERVE, "start_rewrite_attempt", *tail]
    assert not h.db.open


# ---------- the start marker ----------


@pytest.mark.parametrize("outcome", [*NOT_APPLIED, "applied", None, True])
def test_a_marker_that_was_not_applied_halts_without_a_call(h, outcome):
    h.set("mark_llm_started", outcome)
    assert_stop(h.run(), ContextReason.START_MARK_REFUSED)
    assert h.events == TO_MARK


@pytest.mark.parametrize("leave_open", [False, True])
@pytest.mark.parametrize("error", [Boom(MARK), db_error()])
def test_a_raising_marker_releases_the_attempt_and_uses_the_original(
    h, error, leave_open
):
    h.set("mark_llm_started", error=error, leave_open=leave_open)
    assert_original(h.run(), ContextReason.RELEASED_BEFORE_CALL)
    tail = ["rollback"] if leave_open else []
    assert h.events == [*TO_MARK, *tail, "fail_before_call"]
    release = h.calls["fail_before_call"][0]
    assert release.args == (h.db, ATTEMPT_ID, codes.INTERNAL_ERROR)
    assert not release.open


@pytest.mark.parametrize("outcome", [*NOT_APPLIED, "applied", None])
def test_a_release_that_was_not_applied_halts(h, outcome):
    h.set("mark_llm_started", error=Boom(MARK))
    h.set("fail_before_call", outcome)
    assert_stop(h.run(), ContextReason.START_MARK_FAILED)
    assert h.events == [*TO_MARK, "fail_before_call"]


@pytest.mark.parametrize("leave_open", [False, True])
def test_a_raising_release_halts(h, leave_open):
    h.set("mark_llm_started", error=Boom(MARK))
    h.set("fail_before_call", error=db_error(), leave_open=leave_open)
    assert_stop(h.run(), ContextReason.START_MARK_FAILED)
    tail = ["rollback"] if leave_open else []
    assert h.events == [*TO_MARK, "fail_before_call", *tail]
    assert not h.db.open


# ---------- the transaction precondition ----------


def test_an_open_transaction_prevents_the_provider_call(h):
    h.set("mark_llm_started", APPLIED, leave_open=True)
    assert_stop(h.run(), ContextReason.TRANSACTION_OPEN)
    assert h.events == [*TO_MARK, "rollback"]
    assert "provider" not in h.calls
    assert not h.db.open


def test_a_failing_transaction_check_propagates_without_a_call(h, monkeypatch):
    def broken():
        raise Boom("check failed")

    monkeypatch.setattr(h.db, "in_transaction", broken)
    with pytest.raises(Boom, match="check failed"):
        h.run()
    assert h.events == TO_MARK


# ---------- the provider call and settlement ----------


class ResultSubclass(ProviderResult):
    pass


WRONG_RESULTS = {
    "none": None,
    "str": REWRITE,
    "lookalike": SimpleNamespace(content=REWRITE, usage=None),
    "subclass": ResultSubclass(completed(REWRITE).kind, content=REWRITE),
}


@pytest.mark.parametrize("kind", ["raises", *WRONG_RESULTS])
def test_a_raising_or_wrong_type_provider_is_settled_as_raised(h, kind):
    if kind == "raises":
        h.set("provider", error=Boom(MARK))
    else:
        h.set("provider", WRONG_RESULTS[kind])
    assert_original(h.run(), ContextReason.PROVIDER_CALL_FAILED)
    assert h.events == [*TO_PROVIDER, "settle_rewrite_raised"]
    assert h.calls["settle_rewrite_raised"][0].args == (h.db, ATTEMPT_ID)


@pytest.mark.parametrize(
    ("result", "status"),
    [
        (completed("UNRESOLVED"), ContextStatus.UNRESOLVED),
        (completed(QUESTION), ContextStatus.UNCHANGED),
        (completed(f"two\n{MARK} lines"), ContextStatus.INVALID_OUTPUT),
        (unusable(), ContextStatus.PROVIDER_FAILURE),
        (unusable(ProviderUsage(3, 4)), ContextStatus.PROVIDER_FAILURE),
        (rate_limited(10), ContextStatus.PROVIDER_FAILURE),
        (rejected(), ContextStatus.PROVIDER_FAILURE),
        (uncertain(), ContextStatus.PROVIDER_FAILURE),
    ],
)
def test_a_settled_result_without_a_rewrite_uses_the_original(
    h, caplog, result, status
):
    h.set("provider", result)
    with caplog.at_level(logging.INFO, logger=step_module.__name__):
        assert_original(h.run(), ContextReason.REWRITE_NOT_USED)
    assert h.events == [*TO_PROVIDER, "settle_rewrite"]
    assert caplog.messages == [
        f"contextualization decision: request_id={REQUEST_ID} outcome={status.name}"
    ]


SETTLEMENTS = {
    "settle_rewrite": Behaviour(completed(REWRITE)),
    "settle_rewrite_raised": Behaviour(error=Boom(MARK)),
}


@pytest.mark.parametrize("outcome", [*NOT_APPLIED, "applied", None, True])
@pytest.mark.parametrize("settlement", sorted(SETTLEMENTS))
def test_a_settlement_that_was_not_applied_halts(h, monkeypatch, settlement, outcome):
    def forbidden(*args, **kwargs):
        raise AssertionError("an unsettled rewrite must not be interpreted")

    monkeypatch.setattr(step_module, "interpret_rewrite", forbidden)
    h.fakes["provider"] = SETTLEMENTS[settlement]
    h.set(settlement, outcome)
    assert_stop(h.run(), ContextReason.SETTLEMENT_REFUSED)
    assert h.events == [*TO_PROVIDER, settlement]


@pytest.mark.parametrize("leave_open", [False, True])
@pytest.mark.parametrize("error", [Boom(MARK), db_error()])
@pytest.mark.parametrize("settlement", sorted(SETTLEMENTS))
def test_a_raising_settlement_halts_and_is_not_replaced_by_another(
    h, settlement, error, leave_open
):
    h.fakes["provider"] = SETTLEMENTS[settlement]
    h.set(settlement, error=error, leave_open=leave_open)
    assert_stop(h.run(), ContextReason.SETTLEMENT_FAILED)
    tail = ["rollback"] if leave_open else []
    assert h.events == [*TO_PROVIDER, settlement, *tail]
    assert not h.db.open


# ---------- interpretation ----------


@pytest.mark.parametrize("error", [TypeError(MARK), ValueError(MARK)])
def test_an_interpretation_error_after_settlement_uses_the_original(
    h, monkeypatch, error
):
    def broken(*args):
        raise error

    monkeypatch.setattr(step_module, "interpret_rewrite", broken)
    assert_original(h.run(), ContextReason.INTERPRETATION_FAILED)
    assert h.events == [*TO_PROVIDER, "settle_rewrite"]


def test_an_unexpected_interpretation_error_halts(h, monkeypatch):
    def broken(*args):
        raise Boom(MARK)

    monkeypatch.setattr(step_module, "interpret_rewrite", broken)
    assert_stop(h.run(), ContextReason.UNEXPECTED_ERROR)


@pytest.mark.parametrize(
    "value", [None, REWRITE, SimpleNamespace(status=ContextStatus.REWRITTEN)]
)
def test_an_unrecognized_interpretation_halts(h, monkeypatch, value):
    monkeypatch.setattr(step_module, "interpret_rewrite", lambda *a: value)
    assert_stop(h.run(), ContextReason.UNEXPECTED_ERROR)


# ---------- propagation ----------


def fail_at(h, place):
    """Arrange an error at ``place`` that leaves a transaction needing a rollback."""
    if place == "fail_before_call":
        h.set("mark_llm_started", error=db_error())
        h.set(place, error=db_error(), leave_open=True)
    elif place == "open_before_call":
        h.set("mark_llm_started", APPLIED, leave_open=True)
    else:
        if place == "settle_rewrite_raised":
            h.set("provider", error=Boom(MARK))
        h.set(place, error=db_error(), leave_open=True)


ROLLBACK_PLACES = [
    "get_request_result",
    "load_recent_turns",
    "start_rewrite_attempt",
    "mark_llm_started",
    "fail_before_call",
    "open_before_call",
    "settle_rewrite",
    "settle_rewrite_raised",
]


@pytest.mark.parametrize("place", ROLLBACK_PLACES)
def test_a_failed_rollback_propagates_unchained_and_unlogged(h, caplog, place):
    fail_at(h, place)
    failure = Boom("rollback failed")
    h.db.rollback_error = failure
    with caplog.at_level(logging.DEBUG), pytest.raises(Boom) as caught:
        h.run()
    assert caught.value is failure
    assert caught.value.__context__ is None  # no earlier error travels with it
    assert h.events[-1] == "rollback"
    assert caplog.records == []
    if place == "mark_llm_started":
        assert "fail_before_call" not in h.calls
    if place in ("mark_llm_started", "fail_before_call", "open_before_call"):
        assert "provider" not in h.calls


@pytest.mark.parametrize(
    "name",
    [
        "get_request_result",
        "load_recent_turns",
        "start_rewrite_attempt",
        "mark_llm_started",
        "fail_before_call",
        "provider",
        "settle_rewrite",
        "settle_rewrite_raised",
    ],
)
def test_a_base_exception_is_never_turned_into_a_decision(h, name):
    if name == "fail_before_call":
        h.set("mark_llm_started", error=Boom(MARK))
    if name == "settle_rewrite_raised":
        h.set("provider", error=Boom(MARK))
    h.set(name, error=KeyboardInterrupt())
    with pytest.raises(KeyboardInterrupt):
        h.run()
    assert h.events[-1] == name


# ---------- the real transaction lifecycle ----------


class ScriptedResult:
    def __init__(self, value):
        self.value = value

    def _value(self):
        return self.value

    first = all = scalar_one = scalar_one_or_none = _value


class ScriptedSession(Session):
    """A real, unbound ``Session`` that answers statements from a script.

    ``execute`` does what SQLAlchemy 2.0's does before it reaches a connection: it joins the
    open transaction, or autobegins one (the private ``_autobegin_t``). Begin, commit and
    rollback are untouched, so a ``begin()`` over an open transaction really raises.
    """

    def __init__(self, *answers):
        super().__init__()
        self.answers = list(answers)
        self.log = []
        event.listen(self, "after_transaction_create", self._opened)
        event.listen(self, "after_transaction_end", self._closed)

    def _opened(self, session, transaction):
        self.log.append(f"open:{transaction.origin.name}")

    def _closed(self, session, transaction):
        self.log.append("close")

    def execute(self, statement, params=None, **kwargs):
        self._autobegin_t()
        self.log.append("execute")
        return ScriptedResult(self.answers.pop(0))


def transaction(statements):
    """The log of one explicitly begun transaction that ran ``statements`` statements."""
    return ["open:BEGIN", *["execute"] * statements, "close"]


STORED_ROW = ("in_progress", CONVERSATION_ID, 2, None, None)
HISTORY_ROWS = [  # newest first, as the history query returns them
    SimpleNamespace(id=2, seq=2, role="assistant", content=f"{MARK}-answer"),
    SimpleNamespace(id=1, seq=1, role="user", content=EARLIER),
]
RESERVATION_ANSWERS = [
    OWNER_ID,  # owner row lock
    "in_progress",  # request row lock
    [],  # existing attempts
    datetime(2026, 1, 1, tzinfo=UTC),  # database clock
    0,  # usage today
    ATTEMPT_ID,  # inserted attempt
]


def test_the_session_model_autobegins_and_then_refuses_begin():
    # Control: the hazard the tests below must be able to see.
    db = ScriptedSession(1)
    db.execute(select(literal(1)))
    assert db.in_transaction()
    assert db.log == ["open:AUTOBEGIN", "execute"]
    with pytest.raises(InvalidRequestError):
        db.begin()


@pytest.mark.parametrize("row", [STORED_ROW, None], ids=["found", "missing"])
def test_the_request_lookup_closes_its_transaction(row):
    db = ScriptedSession(row)
    result = get_request_result(db, OWNER_ID, REQUEST_ID)
    assert result == (None if row is None else RequestResult(*row))
    assert not db.in_transaction()
    assert db.log == transaction(1)
    db.begin()  # what the history read does next
    db.rollback()


@pytest.mark.parametrize("provider_raises", [False, True], ids=["result", "raises"])
def test_the_real_dependencies_keep_the_transaction_boundaries(
    monkeypatch, provider_raises
):
    monkeypatch.setattr(chat_config, "CONTEXTUALIZATION_ACTIVATION_APPROVED", True)
    settings = chat_config.ChatSettings(
        SecretStr("test-key"), DAILY_LIMIT, "test-model", True
    )
    db = ScriptedSession(
        STORED_ROW,
        HISTORY_ROWS,
        *RESERVATION_ANSWERS,
        (ATTEMPT_ID,),  # start marker applied
        "rewrite",  # settlement reads the attempt's purpose
        (ATTEMPT_ID,),  # settlement applied
    )

    def rewrite(*args, **kwargs):
        assert not db.in_transaction()
        db.log.append("provider")
        if provider_raises:
            raise Boom(MARK)
        return completed(REWRITE, ProviderUsage(10, 5))

    step = ContextualizationStep(SimpleNamespace(rewrite=rewrite), settings)
    decision = step(db, owner_id=OWNER_ID, request_id=REQUEST_ID, question=QUESTION)

    if provider_raises:
        assert_original(decision, ContextReason.PROVIDER_CALL_FAILED)
    else:
        assert decision.reason is ContextReason.REWRITE_ACCEPTED
        assert decision.query == REWRITE
    assert db.log == [
        *transaction(1),  # request lookup
        *transaction(1),  # history
        *transaction(len(RESERVATION_ANSWERS)),  # reservation
        *transaction(1),  # start marker
        "provider",
        *transaction(1),  # settlement: purpose
        *transaction(1),  # settlement: update
    ]
    assert db.answers == []
    assert not db.in_transaction()


def test_a_transaction_already_open_at_entry_is_rolled_back_and_halts(monkeypatch):
    monkeypatch.setattr(chat_config, "CONTEXTUALIZATION_ACTIVATION_APPROVED", True)
    settings = chat_config.ChatSettings(
        SecretStr("test-key"), DAILY_LIMIT, "test-model", True
    )
    db = ScriptedSession(1)
    db.execute(select(literal(1)))  # the caller's read autobegins and is not closed
    # A provider without a rewrite method: reaching it would not give this decision.
    step = ContextualizationStep(SimpleNamespace(), settings)
    decision = step(db, owner_id=OWNER_ID, request_id=REQUEST_ID, question=QUESTION)
    assert_stop(decision, ContextReason.REQUEST_LOOKUP_FAILED)
    assert db.log == ["open:AUTOBEGIN", "execute", "close"]
    assert not db.in_transaction()


# ---------- logging and repr ----------


def scenario(h, name):
    if name == "accepted":
        return
    if name == "provider-error":
        h.set("provider", error=Boom(f"{MARK}-provider"))
    elif name == "history-error":
        h.set("load_recent_turns", error=db_error())
    elif name == "planning":
        h.set("load_recent_turns", ())
    elif name == "no-conversation":
        h.set("get_request_result", RequestResult("in_progress", None, 1, None, None))
    elif name == "lookup-error":
        h.set("get_request_result", error=db_error())
    elif name == "reserve-error":
        h.set("start_rewrite_attempt", error=Boom(MARK))
    elif name == "mark-error":
        h.set("mark_llm_started", error=Boom(MARK))
    elif name == "settle-error":
        h.set("settle_rewrite", error=db_error())
    elif name == "unusable-output":
        h.set("provider", completed(f"{MARK}-one\n{MARK}-two"))
    else:
        raise AssertionError(name)


@pytest.mark.parametrize(
    ("name", "outcome", "level"),
    [
        ("accepted", "REWRITTEN", logging.INFO),
        ("provider-error", "PROVIDER_CALL_FAILED", logging.INFO),
        ("history-error", "HISTORY_UNAVAILABLE", logging.INFO),
        ("planning", "NO_HISTORY", logging.INFO),
        ("no-conversation", "NO_CONVERSATION", logging.INFO),
        ("lookup-error", "REQUEST_LOOKUP_FAILED", logging.WARNING),
        ("reserve-error", "RESERVATION_FAILED", logging.WARNING),
        ("mark-error", "RELEASED_BEFORE_CALL", logging.INFO),
        ("settle-error", "SETTLEMENT_FAILED", logging.WARNING),
        ("unusable-output", "INVALID_OUTPUT", logging.INFO),
    ],
)
def test_one_log_line_with_only_the_request_id_and_a_name(
    h, caplog, name, outcome, level
):
    scenario(h, name)
    with caplog.at_level(logging.DEBUG):
        decision = h.run()
    (record,) = caplog.records
    assert record.name == step_module.__name__
    assert record.levelno == level
    assert record.args == (REQUEST_ID, outcome)
    assert record.getMessage() == (
        f"contextualization decision: request_id={REQUEST_ID} outcome={outcome}"
    )
    assert record.exc_info is None and record.stack_info is None
    for hidden in (MARK, str(CONVERSATION_ID), "Boom", "OperationalError"):
        assert hidden not in caplog.text
    assert MARK not in repr(decision) and MARK not in str(decision)


def test_a_request_id_that_is_not_an_int_is_not_logged(h, caplog):
    h.set("get_request_result", error=Boom(MARK))
    with caplog.at_level(logging.DEBUG):
        h.step(h.db, owner_id=OWNER_ID, request_id=f"{MARK}-id", question=QUESTION)
    assert caplog.messages == [
        "contextualization decision: request_id=None outcome=REQUEST_LOOKUP_FAILED"
    ]


# ---------- ContextDecision ----------

ORIGINAL_REASONS = {
    "NO_CONVERSATION",
    "HISTORY_UNAVAILABLE",
    "PLAN_FALLBACK",
    "QUOTA_EXCEEDED",
    "REWRITE_ALREADY_ATTEMPTED",
    "GENERATION_ALREADY_PRESENT",
    "RELEASED_BEFORE_CALL",
    "PROVIDER_CALL_FAILED",
    "REWRITE_NOT_USED",
    "INTERPRETATION_FAILED",
}
HALT_REASONS = {
    "REQUEST_LOOKUP_FAILED",
    "REQUEST_CEILING_EXCEEDED",
    "RESERVATION_FAILED",
    "RESERVATION_UNRECOGNIZED",
    "START_MARK_REFUSED",
    "START_MARK_FAILED",
    "TRANSACTION_OPEN",
    "SETTLEMENT_REFUSED",
    "SETTLEMENT_FAILED",
    "UNEXPECTED_ERROR",
}
# (reason name) -> (action, stop kind), written independently of the module's table.
EXPECTED_RULES = {
    "REWRITE_ACCEPTED": (ContextAction.USE_REWRITE, None),
    **{name: (ContextAction.USE_ORIGINAL, None) for name in ORIGINAL_REASONS},
    "REQUEST_NOT_FOUND": (ContextAction.STOP, StopKind.NOT_FOUND),
    "REQUEST_NOT_IN_PROGRESS": (ContextAction.STOP, StopKind.FINALIZED),
    "ATTEMPT_ALREADY_RUNNING": (ContextAction.STOP, StopKind.RUNNING_ELSEWHERE),
    **{name: HALTED for name in HALT_REASONS},
}
REWRITTEN = Contextualization(ContextStatus.REWRITTEN, QUESTION, REWRITE)
FALLBACKS = [
    Contextualization(status, QUESTION, QUESTION)
    for status in ContextStatus
    if status is not ContextStatus.REWRITTEN
]


def test_the_closed_enums():
    assert [m.name for m in ContextAction] == ["USE_ORIGINAL", "USE_REWRITE", "STOP"]
    assert [m.name for m in StopKind] == [
        "NOT_FOUND",
        "FINALIZED",
        "RUNNING_ELSEWHERE",
        "HALTED",
    ]
    assert {m.name for m in ContextReason} == set(EXPECTED_RULES)


def test_every_combination_is_accepted_exactly_when_the_rules_allow_it():
    originals = [None, QUESTION, ""]
    rewrites = [None, REWRITTEN, *FALLBACKS]
    accepted = 0
    for action, reason, stop_kind, original, rewrite in itertools.product(
        ContextAction, ContextReason, [None, *StopKind], originals, rewrites
    ):
        allowed = (
            EXPECTED_RULES[reason.name] == (action, stop_kind)
            and {
                ContextAction.USE_ORIGINAL: original is not None and rewrite is None,
                ContextAction.USE_REWRITE: original is None and rewrite is REWRITTEN,
                ContextAction.STOP: original is None and rewrite is None,
            }[action]
        )
        arguments = (action, reason, original, rewrite, stop_kind)
        if not allowed:
            with pytest.raises(ValueError) as caught:
                ContextDecision(*arguments)
            assert MARK not in str(caught.value)
            continue
        accepted += 1
        decision = ContextDecision(*arguments)
        expected_query = {
            ContextAction.USE_ORIGINAL: original,
            ContextAction.USE_REWRITE: REWRITE,
            ContextAction.STOP: None,
        }[action]
        assert decision.query == expected_query
        assert MARK not in repr(decision)
    # Two originals for each USE_ORIGINAL reason, one form for every other reason.
    assert accepted == len(EXPECTED_RULES) + len(ORIGINAL_REASONS)


class StrSubclass(str):
    pass


class ContextualizationSubclass(Contextualization):
    pass


@pytest.mark.parametrize(
    "changes",
    [
        {"action": "use_original"},
        {"action": None},
        {"reason": "quota_exceeded"},
        {"reason": None},
        {"original_question": StrSubclass(QUESTION)},
        {"original_question": QUESTION.encode()},
        {"rewrite": REWRITE},
        {"rewrite": SimpleNamespace(status=ContextStatus.REWRITTEN, query=REWRITE)},
        {
            "rewrite": ContextualizationSubclass(
                ContextStatus.REWRITTEN, QUESTION, REWRITE
            )
        },
        {"stop_kind": "halted"},
    ],
)
def test_wrong_types_raise_without_the_text(changes):
    values = {
        "action": ContextAction.USE_ORIGINAL,
        "reason": ContextReason.QUOTA_EXCEEDED,
        "original_question": QUESTION,
    }
    with pytest.raises(TypeError) as caught:
        ContextDecision(**{**values, **changes})
    assert MARK not in str(caught.value)


def test_a_reason_without_a_rule_cannot_be_built(monkeypatch):
    monkeypatch.delitem(step_module._REASON_RULES, ContextReason.QUOTA_EXCEEDED)
    with pytest.raises(ValueError):
        ContextDecision(
            ContextAction.USE_ORIGINAL, ContextReason.QUOTA_EXCEEDED, QUESTION
        )


def test_a_decision_is_frozen_and_replace_revalidates():
    stop = ContextDecision(
        ContextAction.STOP,
        ContextReason.SETTLEMENT_FAILED,
        stop_kind=StopKind.HALTED,
    )
    with pytest.raises(dataclasses.FrozenInstanceError):
        stop.action = ContextAction.USE_ORIGINAL
    for changes in (
        {"original_question": QUESTION},
        {"rewrite": REWRITTEN},
        {"stop_kind": StopKind.NOT_FOUND},
        {"stop_kind": None},
        {"action": ContextAction.USE_ORIGINAL},
    ):
        with pytest.raises(ValueError):
            dataclasses.replace(stop, **changes)


# ---------- isolation ----------


def imported(path):
    for node in ast.walk(ast.parse(path.read_text(encoding="utf-8-sig"))):
        if isinstance(node, ast.Import):
            yield from (alias.name for alias in node.names)
        elif isinstance(node, ast.ImportFrom):
            yield node.module or ""
            yield from (f"{node.module}.{alias.name}" for alias in node.names)


def test_only_the_api_dependencies_import_the_step():
    users = [
        path.relative_to(APP_DIR).as_posix()
        for path in APP_DIR.rglob("*.py")
        if any("chat_contextualization_step" in name for name in imported(path))
    ]
    assert users == ["api/chat_deps.py"]


def test_the_step_imports_no_client_pipeline_or_request_writer():
    names = set(imported(Path(step_module.__file__)))
    forbidden = (
        "groq",
        "httpx",
        "langgraph",
        "app.rag.chat_provider_groq",
        "app.rag.chat_pipeline",
        "app.core.database",
    )
    assert not [name for name in names if name.startswith(forbidden)]
    prefix = "app.rag.chat_request_finalization."
    assert {name for name in names if name.startswith(prefix)} == {
        f"{prefix}RequestResult",
        f"{prefix}get_request_result",
    }
