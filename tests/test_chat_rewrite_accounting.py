"""R5.2: the accounting foundation for the one question-rewrite attempt of a request.

Reservation, settlement, numbering, retry counting, the reservation ceiling, recovery and
finalization, with seeded rows and hand-built provider results only: no provider is called
and nothing integrates a rewrite call into the pipeline.
"""

from datetime import UTC, datetime, timedelta

import pytest
from pydantic import SecretStr
from sqlalchemy.exc import IntegrityError

from app.core.chat_config import (
    LEASE_SECONDS,
    MAX_REQUEST_RESERVATION,
    MAX_REWRITE_RESERVATION,
    PER_REQUEST_TOKEN_CEILING,
    ChatSettings,
)
from app.core.database import SessionLocal
from app.rag import chat_error_codes as codes
from app.rag.chat_attempt_lifecycle import (
    AttemptLifecycleArgumentError,
    ExpireOutcome,
    TransitionOutcome,
    expire_stale_attempt,
    fail_before_call,
    mark_llm_started,
    mark_rate_limited,
    settle_rewrite_rejected,
    settle_rewrite_succeeded,
)
from app.rag.chat_attempt_start import (
    AttemptStartArgumentError,
    AttemptStartOutcome,
    RewriteStartOutcome,
    start_attempt,
    start_rewrite_attempt,
)
from app.rag.chat_pipeline import (
    PipelineOutcome,
    RecoveryOutcome,
    finalize_after_terminal_attempt,
    read_attempt_summary,
    recover_request,
)
from app.rag.chat_provider import (
    ProviderUsage,
    completed,
    rate_limited,
    rejected,
    uncertain,
    unusable,
)
from app.rag.chat_quota_usage import get_daily_usage
from app.rag.chat_request_finalization import (
    FailAfterGenerationOutcome,
    PublishOutcome,
    RejectOutcome,
    fail_request_after_generation,
    publish_success,
    reject_and_fail_request,
)
from app.rag.chat_rewrite_accounting import settle_rewrite, settle_rewrite_raised
from tests.chat_fakes import ScriptedProvider
from tests.chat_invariants import assert_valid, state_of
from tests.chat_pipeline_db import (
    add_attempt,
    attempt_history,
    expire_lease,
    make_request,
    make_user,
    request_row,
    rows,
    run_threads,
    snapshot,
)
from tests.test_chat_pipeline import QUESTION, USAGE, make_world, run

LIMIT = 10_000_000
HOUR = timedelta(hours=1)
REWRITE_STATUSES = (
    "succeeded",
    "failed_before_call",
    "failed_with_usage",
    "rate_limited",
    "uncertain",
    "abandoned",
    "rejected",
)
ALL_RESULTS = (
    completed("text", ProviderUsage(30, 5)),
    completed("text"),
    unusable(ProviderUsage(30, 5)),
    unusable(),
    uncertain(codes.PROVIDER_TIMEOUT),
    rate_limited(0),
    rejected(),
)


# ---------------------------------------------------------------- helpers


@pytest.fixture
def owner():
    return make_user("rewrite@example.com")


def start_rewrite(owner, rid, reserved=500, limit=LIMIT):
    with SessionLocal() as db:
        result = start_rewrite_attempt(
            db,
            owner,
            rid,
            reserved_tokens=reserved,
            daily_limit_tokens=limit,
            lease_seconds=LEASE_SECONDS,
        )
        assert not db.in_transaction()
    return result


def start_generation(owner, rid, reserved=100, limit=LIMIT):
    with SessionLocal() as db:
        return start_attempt(
            db,
            owner,
            rid,
            reserved_tokens=reserved,
            daily_limit_tokens=limit,
            lease_seconds=LEASE_SECONDS,
        )


def call(function, *args, **kwargs):
    with SessionLocal() as db:
        result = function(db, *args, **kwargs)
        assert not db.in_transaction()
    return result


def started_rewrite(owner, rid, reserved=500):
    attempt_id = start_rewrite(owner, rid, reserved).attempt_id
    assert call(mark_llm_started, attempt_id) is TransitionOutcome.APPLIED
    return attempt_id


def started_generation(owner, rid, reserved=100, limit=LIMIT):
    result = start_generation(owner, rid, reserved, limit)
    assert result.outcome is AttemptStartOutcome.STARTED
    assert call(mark_llm_started, result.attempt_id) is TransitionOutcome.APPLIED
    return result


def seed(rid, status, number=1, purpose="rewrite", reserved=500, **overrides):
    """One settled attempt of ``status`` that satisfies every CHECK."""
    fields = {
        "succeeded": {"charged": reserved},
        "failed_before_call": {"charged": 0, "started": None},
        "failed_with_usage": {"charged": 10, "usage": (7, 3)},
        "rate_limited": {
            "charged": 0,
            "error_code": codes.PROVIDER_RATE_LIMITED,
        },
        "uncertain": {"charged": reserved, "error_code": codes.PROVIDER_TIMEOUT},
        "abandoned": {"charged": 0, "started": None, "error_code": "lease_expired"},
        "rejected": {"charged": 0, "error_code": codes.PROVIDER_REJECTED},
        "running": {},
    }[status]
    add_attempt(
        rid,
        status,
        number=number,
        purpose=purpose,
        reserved=reserved,
        **{**fields, **overrides},
    )


def attempts(rid):
    return rows(
        "SELECT attempt_number, purpose, status, charged_tokens, error_code"
        " FROM chat_request_attempts WHERE request_id = :r ORDER BY attempt_number",
        r=rid,
    )


def used_today(owner):
    return call(get_daily_usage, owner, datetime.now(UTC).date()).total_tokens


# ---------------------------------------------------------------- admission


def test_a_rewrite_reserves_attempt_one_without_starting_it(owner):
    rid = make_request(owner)
    result = start_rewrite(owner, rid, reserved=MAX_REWRITE_RESERVATION)
    assert (result.outcome, result.attempt_number, result.used_tokens) == (
        RewriteStartOutcome.STARTED,
        1,
        0,
    )
    [row] = rows("SELECT * FROM chat_request_attempts")  # visible to another session
    assert (row.id, row.purpose, row.status) == (
        result.attempt_id,
        "rewrite",
        "running",
    )
    assert row.llm_started_at is None and row.reserved_tokens == 1456
    assert request_row(rid).status == "in_progress"


@pytest.mark.parametrize("status", REWRITE_STATUSES)
def test_a_rewrite_is_never_reserved_twice(owner, status):
    rid = make_request(owner)
    seed(rid, status)
    before = snapshot()
    result = start_rewrite(owner, rid)
    assert result.outcome is RewriteStartOutcome.REWRITE_ALREADY_ATTEMPTED
    assert snapshot() == before


@pytest.mark.parametrize("purpose", ["rewrite", "generation"])
@pytest.mark.parametrize("lease_delta", [HOUR, -HOUR])
def test_any_running_attempt_blocks_a_rewrite_even_if_expired(
    owner, purpose, lease_delta
):
    rid = make_request(owner)
    seed(rid, "running", purpose=purpose, lease_delta=lease_delta)
    before = snapshot()
    result = start_rewrite(owner, rid)
    assert result.outcome is RewriteStartOutcome.ATTEMPT_ALREADY_RUNNING
    assert snapshot() == before


@pytest.mark.parametrize("status", REWRITE_STATUSES)
def test_no_rewrite_after_any_generation_attempt(owner, status):
    rid = make_request(owner)
    seed(rid, status, purpose="generation")
    before = snapshot()
    result = start_rewrite(owner, rid)
    assert result.outcome is RewriteStartOutcome.GENERATION_ALREADY_PRESENT
    assert snapshot() == before


def test_rewrite_ownership_and_request_status_refusals_write_nothing(owner):
    other = make_user("other@example.com")
    mine = make_request(owner)
    done = make_request(owner, status="failed")
    before = snapshot()
    found = RewriteStartOutcome.REQUEST_NOT_FOUND
    assert start_rewrite(other, mine).outcome is found
    assert start_rewrite(owner, 999_999).outcome is found
    assert start_rewrite(999_999, mine).outcome is found
    assert (
        start_rewrite(owner, done).outcome
        is RewriteStartOutcome.REQUEST_NOT_IN_PROGRESS
    )
    assert snapshot() == before


def test_an_oversized_rewrite_reservation_is_refused(owner):
    rid = make_request(owner)
    result = start_rewrite(owner, rid, reserved=MAX_REWRITE_RESERVATION + 1)
    assert result.outcome is RewriteStartOutcome.REQUEST_CEILING_EXCEEDED
    assert attempts(rid) == []


def test_a_rewrite_needs_daily_room_for_itself_and_a_maximum_generation(owner):
    earlier = make_request(owner)
    seed(earlier, "succeeded", purpose="generation", reserved=200)
    rid = make_request(owner)
    needed = 200 + 500 + MAX_REQUEST_RESERVATION
    refused = start_rewrite(owner, rid, reserved=500, limit=needed - 1)
    assert (refused.outcome, refused.used_tokens) == (
        RewriteStartOutcome.QUOTA_EXCEEDED,
        200,
    )
    assert attempts(rid) == [] and request_row(rid).status == "in_progress"
    admitted = start_rewrite(owner, rid, reserved=500, limit=needed)
    assert admitted.outcome is RewriteStartOutcome.STARTED


@pytest.mark.parametrize(
    "name", ["reserved_tokens", "daily_limit_tokens", "lease_seconds"]
)
def test_rewrite_arguments_are_validated(owner, name):
    arguments = {"reserved_tokens": 1, "daily_limit_tokens": 1, "lease_seconds": 1}
    arguments[name] = 0
    with SessionLocal() as db, pytest.raises(AttemptStartArgumentError):
        start_rewrite_attempt(db, owner, make_request(owner), **arguments)


def test_concurrent_rewrite_starts_admit_exactly_one(owner):
    rid = make_request(owner)
    results = run_threads(
        8,
        lambda db, i: start_rewrite_attempt(
            db,
            owner,
            rid,
            reserved_tokens=10,
            daily_limit_tokens=LIMIT,
            lease_seconds=LEASE_SECONDS,
        ),
    )
    outcomes = [r.outcome for r in results]
    assert outcomes.count(RewriteStartOutcome.STARTED) == 1
    assert set(outcomes) <= {
        RewriteStartOutcome.STARTED,
        RewriteStartOutcome.ATTEMPT_ALREADY_RUNNING,
    }
    assert len(attempts(rid)) == 1


def test_the_database_allows_one_rewrite_row_and_a_success_of_each_purpose(owner):
    rid = make_request(owner)
    seed(rid, "succeeded")
    with pytest.raises(IntegrityError) as second:
        seed(rid, "abandoned", number=2)
    assert second.value.orig.diag.constraint_name == (
        "uq_chat_request_attempts_one_rewrite"
    )
    seed(rid, "succeeded", number=2, purpose="generation")
    with pytest.raises(IntegrityError) as again:
        seed(rid, "succeeded", number=3, purpose="generation")
    assert again.value.orig.diag.constraint_name == (
        "uq_chat_request_attempts_one_succeeded"
    )


def test_an_unknown_purpose_is_rejected_by_the_database(owner):
    with pytest.raises(IntegrityError) as bad:
        seed(make_request(owner), "abandoned", purpose="summary")
    assert bad.value.orig.diag.constraint_name == (
        "ck_chat_request_attempts_purpose_valid"
    )


def test_generation_rows_are_labelled_generation(owner):
    rid = make_request(owner)
    start_generation(owner, rid)
    assert [a.purpose for a in attempts(rid)] == ["generation"]


# ---------------------------------------------------------------- settlement


@pytest.mark.parametrize(
    ("result", "status", "charge", "error_code"),
    [
        (ALL_RESULTS[0], "succeeded", 35, None),
        (ALL_RESULTS[1], "succeeded", 500, None),
        (ALL_RESULTS[2], "failed_with_usage", 35, codes.INVALID_RESPONSE),
        (ALL_RESULTS[3], "uncertain", 500, codes.INVALID_RESPONSE),
        (ALL_RESULTS[4], "uncertain", 500, codes.PROVIDER_TIMEOUT),
        (ALL_RESULTS[5], "rate_limited", 0, codes.PROVIDER_RATE_LIMITED),
        (ALL_RESULTS[6], "rejected", 0, codes.PROVIDER_REJECTED),
    ],
)
def test_each_rewrite_outcome_is_charged_and_leaves_the_request_alone(
    owner, result, status, charge, error_code
):
    rid = make_request(owner)
    attempt_id = started_rewrite(owner, rid)
    request_before = tuple(request_row(rid))
    assert call(settle_rewrite, attempt_id, result) is TransitionOutcome.APPLIED
    assert attempts(rid) == [(1, "rewrite", status, charge, error_code)]
    assert attempt_history(rid)[0].reserved_tokens == 500
    assert tuple(request_row(rid)) == request_before
    assert rows("SELECT count(*) FROM messages") == [(0,)]
    assert used_today(owner) == charge
    assert_valid(rid)


def test_a_raised_rewrite_call_keeps_the_reservation(owner):
    rid = make_request(owner)
    attempt_id = started_rewrite(owner, rid)
    assert call(settle_rewrite_raised, attempt_id) is TransitionOutcome.APPLIED
    assert attempts(rid) == [(1, "rewrite", "uncertain", 500, codes.INTERNAL_ERROR)]


def test_a_rewrite_that_never_called_the_provider_charges_nothing(owner):
    rid = make_request(owner)
    attempt_id = start_rewrite(owner, rid).attempt_id
    outcome = call(fail_before_call, attempt_id, codes.INTERNAL_ERROR)
    assert outcome is TransitionOutcome.APPLIED
    assert attempts(rid)[0][2:4] == ("failed_before_call", 0)


@pytest.mark.parametrize("result", ALL_RESULTS)
def test_an_unstarted_rewrite_cannot_be_settled_with_a_response(owner, result):
    rid = make_request(owner)
    attempt_id = start_rewrite(owner, rid).attempt_id
    before = snapshot()
    assert call(settle_rewrite, attempt_id, result) is TransitionOutcome.WRONG_PHASE
    assert snapshot() == before


def test_the_start_marker_applies_only_once(owner):
    attempt_id = started_rewrite(owner, make_request(owner))
    assert call(mark_llm_started, attempt_id) is TransitionOutcome.WRONG_PHASE


@pytest.mark.parametrize("result", ALL_RESULTS)
def test_a_stale_response_cannot_overwrite_a_recovered_rewrite(owner, result):
    rid = make_request(owner)
    attempt_id = started_rewrite(owner, rid)
    expire_lease(attempt_id)
    expired = snapshot()
    # Past its lease but not yet reaped: refused, unchanged.
    assert call(settle_rewrite, attempt_id, result) is TransitionOutcome.LEASE_EXPIRED
    assert snapshot() == expired
    assert call(recover_request, owner, rid).outcome is RecoveryOutcome.PROCEED
    recovered = snapshot()
    assert call(settle_rewrite, attempt_id, result) is TransitionOutcome.NOT_RUNNING
    assert call(settle_rewrite_raised, attempt_id) is TransitionOutcome.NOT_RUNNING
    assert snapshot() == recovered
    assert attempts(rid) == [(1, "rewrite", "uncertain", 500, "lease_expired")]


@pytest.mark.parametrize("result", ALL_RESULTS)
def test_a_settled_rewrite_cannot_be_settled_again(owner, result):
    rid = make_request(owner)
    attempt_id = started_rewrite(owner, rid)
    call(settle_rewrite, attempt_id, completed("text", ProviderUsage(1, 1)))
    before = snapshot()
    assert call(settle_rewrite, attempt_id, result) is TransitionOutcome.NOT_RUNNING
    assert snapshot() == before


@pytest.mark.parametrize("result", ALL_RESULTS)
def test_rewrite_settlement_never_touches_a_generation_attempt(owner, result):
    attempt_id = started_generation(owner, make_request(owner)).attempt_id
    before = snapshot()
    assert call(settle_rewrite, attempt_id, result) is TransitionOutcome.WRONG_PHASE
    assert snapshot() == before


def test_the_other_rewrite_transitions_also_refuse_a_generation_attempt(owner):
    attempt_id = started_generation(owner, make_request(owner)).attempt_id
    before = snapshot()
    wrong = TransitionOutcome.WRONG_PHASE
    assert call(settle_rewrite_raised, attempt_id) is wrong
    assert call(settle_rewrite_succeeded, attempt_id, 1, 1) is wrong
    assert call(settle_rewrite_rejected, attempt_id, codes.PROVIDER_REJECTED) is wrong
    assert snapshot() == before


def test_unknown_attempts_and_bad_arguments(owner):
    missing = TransitionOutcome.NOT_FOUND
    assert call(settle_rewrite, 999_999, ALL_RESULTS[0]) is missing
    assert call(settle_rewrite_raised, 999_999) is missing
    with pytest.raises(TypeError):
        call(settle_rewrite, 1, "not a result")
    with pytest.raises(AttemptLifecycleArgumentError):
        call(settle_rewrite_raised, 0)


# ---------------------------------------------------------------- finalization


def test_finalization_refuses_a_rewrite_attempt_id(owner):
    rid = make_request(owner)
    attempt_id = started_rewrite(owner, rid)
    before = snapshot()
    published = call(
        publish_success,
        owner,
        rid,
        attempt_id,
        user_content="q",
        assistant_content="a",
    )
    assert published.outcome is PublishOutcome.REQUEST_NOT_FOUND
    refused = call(
        reject_and_fail_request, owner, rid, attempt_id, codes.PROVIDER_REJECTED
    )
    assert refused.outcome is RejectOutcome.REQUEST_NOT_FOUND
    failed = call(
        fail_request_after_generation, owner, rid, attempt_id, codes.INTERNAL_ERROR
    )
    assert failed.outcome is FailAfterGenerationOutcome.REQUEST_NOT_FOUND
    assert snapshot() == before


# ---------------------------------------------------------------- recovery and fallback


@pytest.mark.parametrize("status", REWRITE_STATUSES)
def test_a_settled_rewrite_is_not_terminal_and_generation_can_publish(owner, status):
    rid = make_request(owner)
    seed(rid, status)
    summary = call(read_attempt_summary, rid)
    assert (summary.running, summary.terminal) == (False, None)
    before = snapshot()
    assert call(recover_request, owner, rid).outcome is RecoveryOutcome.PROCEED
    assert (
        call(finalize_after_terminal_attempt, owner, rid).outcome
        is RecoveryOutcome.PROCEED
    )
    assert snapshot() == before
    generation = started_generation(owner, rid)
    assert generation.attempt_number == 2
    published = call(
        publish_success,
        owner,
        rid,
        generation.attempt_id,
        user_content="q",
        assistant_content="a",
    )
    assert published.outcome is PublishOutcome.PUBLISHED
    assert state_of(rid) == "S7"
    assert_valid(rid)


def test_a_terminal_generation_after_a_rewrite_is_the_one_that_finalizes(owner):
    rid = make_request(owner)
    seed(rid, "rejected")
    seed(
        rid, "uncertain", number=2, purpose="generation", error_code="provider_timeout"
    )
    assert call(read_attempt_summary, rid).terminal.status == "uncertain"
    result = call(recover_request, owner, rid)
    assert (result.outcome, result.error_code) == (
        RecoveryOutcome.FINALIZED,
        "provider_timeout",
    )


@pytest.mark.parametrize(
    ("started", "settled"), [(None, "abandoned"), ("now", "uncertain")]
)
def test_an_expired_rewrite_blocks_generation_until_recovery(owner, started, settled):
    rid = make_request(owner)
    seed(rid, "running", started=started, lease_delta=-HOUR)
    assert (
        start_generation(owner, rid).outcome
        is AttemptStartOutcome.ATTEMPT_ALREADY_RUNNING
    )
    assert call(recover_request, owner, rid).outcome is RecoveryOutcome.PROCEED
    assert attempts(rid)[0][2] == settled
    assert request_row(rid).status == "in_progress"
    assert start_generation(owner, rid).outcome is AttemptStartOutcome.STARTED
    assert (
        call(expire_stale_attempt, rid).outcome is ExpireOutcome.NOTHING_TO_EXPIRE
    )  # the new generation lease is live


def test_a_live_rewrite_means_someone_else_is_working(owner):
    rid = make_request(owner)
    started_rewrite(owner, rid)
    assert call(read_attempt_summary, rid).running is True
    before = snapshot()
    outcome = call(recover_request, owner, rid).outcome
    assert outcome is RecoveryOutcome.IN_PROGRESS_ELSEWHERE
    assert snapshot() == before


# ---------------------------------------------------------------- numbering and 429s


def test_numbers_are_shared_and_a_rewrite_429_does_not_use_the_generation_retry(owner):
    rid = make_request(owner)
    call(settle_rewrite, started_rewrite(owner, rid), rate_limited(0))
    for number in (2, 3):
        generation = started_generation(owner, rid)
        assert generation.attempt_number == number
        call(mark_rate_limited, generation.attempt_id, codes.PROVIDER_RATE_LIMITED)
    before = snapshot()
    fourth = start_generation(owner, rid)
    assert fourth.outcome is AttemptStartOutcome.RETRY_LIMIT_REACHED
    assert snapshot() == before


def test_a_generation_429_releases_its_reservation(owner):
    rid = make_request(owner)
    call(
        settle_rewrite,
        started_rewrite(owner, rid, MAX_REWRITE_RESERVATION),
        completed("text", ProviderUsage(100, 20)),
    )
    limit = 120 + MAX_REQUEST_RESERVATION  # room for exactly one maximum generation
    first = started_generation(owner, rid, MAX_REQUEST_RESERVATION, limit)
    assert used_today(owner) == limit
    call(mark_rate_limited, first.attempt_id, codes.PROVIDER_RATE_LIMITED)
    assert used_today(owner) == 120
    assert attempt_history(rid)[1].charged_tokens == 0
    retry = start_generation(owner, rid, MAX_REQUEST_RESERVATION, limit)
    assert (retry.outcome, retry.attempt_number, retry.used_tokens) == (
        AttemptStartOutcome.STARTED,
        3,
        120,
    )


# ---------------------------------------------------------------- the reservation ceiling


@pytest.mark.parametrize("status", REWRITE_STATUSES)
def test_the_ceiling_counts_the_rewrite_reservation_in_every_status(owner, status):
    rid = make_request(owner)
    seed(rid, status, reserved=MAX_REWRITE_RESERVATION)
    room = PER_REQUEST_TOKEN_CEILING - MAX_REWRITE_RESERVATION
    before = snapshot()
    over = start_generation(owner, rid, reserved=room + 1)
    assert over.outcome is AttemptStartOutcome.REQUEST_CEILING_EXCEEDED
    assert snapshot() == before
    assert (
        start_generation(owner, rid, reserved=room).outcome
        is AttemptStartOutcome.STARTED
    )


def test_an_earlier_429d_generation_is_not_added_to_the_ceiling(owner):
    rid = make_request(owner)
    seed(rid, "succeeded", reserved=MAX_REWRITE_RESERVATION)
    first = started_generation(owner, rid, MAX_REQUEST_RESERVATION)
    call(mark_rate_limited, first.attempt_id, codes.PROVIDER_RATE_LIMITED)
    retry = start_generation(owner, rid, reserved=MAX_REQUEST_RESERVATION)
    assert retry.outcome is AttemptStartOutcome.STARTED


def test_without_a_rewrite_generation_has_no_new_ceiling(owner):
    rid = make_request(owner)
    result = start_generation(owner, rid, reserved=PER_REQUEST_TOKEN_CEILING + 1)
    assert result.outcome is AttemptStartOutcome.STARTED


# ---------------------------------------------------------------- through the pipeline


@pytest.fixture
def world(owner):
    return make_world(owner)


@pytest.mark.parametrize("status", REWRITE_STATUSES)
def test_the_pipeline_answers_the_original_question_after_any_rewrite(
    owner, world, status
):
    rid = make_request(owner)
    seed(rid, status)
    provider = ScriptedProvider([completed("Ok [1].", USAGE)])
    result = run(owner, rid, provider)
    assert result.outcome is PipelineOutcome.ANSWERED
    assert len(provider.calls) == 1 and QUESTION in provider.calls[0][1]
    assert [a[:3] for a in attempts(rid)] == [
        (1, "rewrite", status),
        (2, "generation", "succeeded"),
    ]
    assert_valid(rid)


def test_the_pipeline_retries_a_429_once_as_attempt_three(owner, world):
    rid = make_request(owner)
    seed(rid, "rate_limited")
    provider = ScriptedProvider([rate_limited(0), completed("Ok [1].", USAGE)])
    assert run(owner, rid, provider).outcome is PipelineOutcome.ANSWERED
    assert [a[:3] for a in attempts(rid)] == [
        (1, "rewrite", "rate_limited"),
        (2, "generation", "rate_limited"),
        (3, "generation", "succeeded"),
    ]
    assert_valid(rid)


def test_the_pipeline_makes_no_fourth_attempt(owner, world):
    rid = make_request(owner)
    seed(rid, "succeeded")
    provider = ScriptedProvider([rate_limited(0), rate_limited(0)])
    result = run(owner, rid, provider)
    assert (result.outcome, result.error_code) == (
        PipelineOutcome.FAILED,
        codes.PROVIDER_RATE_LIMITED,
    )
    assert [a[0] for a in attempts(rid)] == [1, 2, 3] and len(provider.calls) == 2
    replay = run(owner, rid, ScriptedProvider([]))
    assert replay.outcome is PipelineOutcome.REPLAYED_FAILURE
    assert len(attempts(rid)) == 3
    assert_valid(rid)


def test_quota_used_up_after_a_rewrite_fails_the_request(owner, world):
    rid = make_request(owner)
    seed(rid, "succeeded")
    settings = ChatSettings(SecretStr("unused"), 501, "m")
    provider = ScriptedProvider([])
    result = run(owner, rid, provider, settings=settings)
    assert (result.outcome, result.error_code) == (
        PipelineOutcome.FAILED,
        codes.QUOTA_EXCEEDED,
    )
    assert provider.calls == [] and len(attempts(rid)) == 1
    assert_valid(rid)


def test_the_pipeline_fails_closed_on_an_impossible_ceiling(owner, world):
    rid = make_request(owner)
    seed(rid, "succeeded", reserved=PER_REQUEST_TOKEN_CEILING)
    provider = ScriptedProvider([])
    result = run(owner, rid, provider)
    assert (result.outcome, result.error_code) == (
        PipelineOutcome.FAILED,
        codes.INTERNAL_ERROR,
    )
    assert provider.calls == [] and len(attempts(rid)) == 1
    assert_valid(rid)
