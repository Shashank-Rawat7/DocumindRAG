"""C10.3 tests: the pure HTTP mapping of chat outcomes (app/api/chat_errors.py).

No Groq, no model. The replay and limitation tests drive the real C9 registration and pipeline
against documind_test with a fake embedder and a provider that must never be called.
"""

import dataclasses
import subprocess
import sys

import numpy as np
import pytest
from pydantic import SecretStr

from app.api import chat_errors as errors
from app.core.chat_config import ChatSettings
from app.rag import chat_error_codes as codes
from app.rag.chat_pipeline import FailureKind, PipelineOutcome, run_chat_pipeline
from app.rag.chat_request_registration import RegistrationOutcome, register_request
from app.rag.embedder import EmbeddingInputTooLongError
from tests.chat_fakes import ScriptedProvider
from tests.chat_pipeline_db import execute, make_user, rows

SETTINGS = ChatSettings(
    groq_api_key=SecretStr("not-a-real-key"), daily_token_limit=1_000_000, model="m"
)
SHA = "a" * 64

EXPECTED_BY_CODE = {
    codes.CONVERSATION_NOT_FOUND: 404,
    codes.NO_CONTEXT: 200,
    codes.QUOTA_EXCEEDED: 429,
    codes.PROVIDER_RATE_LIMITED: 503,
    codes.PROVIDER_TIMEOUT: 504,
    codes.PROVIDER_UNAVAILABLE: 502,
    codes.PROVIDER_REJECTED: 502,
    codes.INVALID_RESPONSE: 502,
    codes.LEASE_EXPIRED: 500,
    codes.INTERNAL_ERROR: 500,
}


# ---------- error codes ----------


def test_every_error_code_has_an_explicit_mapping():
    # Fails when a code is added to ALL_ERROR_CODES without an entry in ERROR_CODE_MAPPING.
    assert set(errors.ERROR_CODE_MAPPING) == set(codes.ALL_ERROR_CODES)


def test_the_expected_table_itself_covers_every_error_code():
    assert set(EXPECTED_BY_CODE) == set(codes.ALL_ERROR_CODES)


@pytest.mark.parametrize("code", sorted(EXPECTED_BY_CODE))
def test_each_error_code_maps_to_its_approved_status(code):
    assert errors.map_error_code(code).status_code == EXPECTED_BY_CODE[code]


def test_no_context_is_a_200_no_answer_and_everything_else_is_an_error():
    mapping = errors.map_error_code(codes.NO_CONTEXT)
    assert (mapping.status_code, mapping.no_answer) == (200, True)
    for code in codes.ALL_ERROR_CODES - {codes.NO_CONTEXT}:
        other = errors.map_error_code(code)
        assert other.no_answer is False
        assert other.status_code >= 400


def test_the_mapping_carries_only_a_status_and_a_fixed_text():
    # No message id, error code, header (so no Retry-After) or provider field can be exposed.
    assert {f.name for f in dataclasses.fields(errors.HttpMapping)} == {
        "status_code",
        "detail",
        "no_answer",
    }


def test_missing_and_foreign_conversations_share_one_neutral_404():
    mapping = errors.map_error_code(codes.CONVERSATION_NOT_FOUND)
    assert (mapping.status_code, mapping.detail) == (404, "Not found")
    assert errors.NOT_FOUND is mapping


def test_internal_failures_share_the_generic_500_text():
    assert errors.map_error_code(codes.LEASE_EXPIRED).detail == "Internal server error"
    assert errors.map_error_code(codes.INTERNAL_ERROR).detail == "Internal server error"


@pytest.mark.parametrize(
    "unknown", ["brand_new_code", "", "INTERNAL_ERROR", None, 500, b"x"]
)
def test_an_unknown_code_fails_closed_as_a_plain_500(unknown):
    mapping = errors.map_error_code(unknown)
    assert mapping == errors.INTERNAL_ERROR
    assert mapping.detail == "Internal server error"


def _all_mappings():
    found = list(errors.ERROR_CODE_MAPPING.values())
    found += [errors.CHAT_UNAVAILABLE, errors.IN_PROGRESS, errors.KEY_REUSED]
    found += [errors.INTERNAL_ERROR, errors.NOT_FOUND]
    return found


def test_public_text_exposes_no_error_code_secret_or_exception_wording():
    forbidden = set(codes.ALL_ERROR_CODES) | {
        "groq",
        "api key",
        "api_key",
        "traceback",
        "exception",
        "langsmith",
        "token limit",
        "sqlalchemy",
        "attempt",
    }
    for mapping in _all_mappings():
        text = mapping.detail.lower()
        assert not any(word in text for word in forbidden), mapping


def test_the_http_mapping_rejects_inconsistent_values():
    with pytest.raises(ValueError):
        errors.HttpMapping(200, "x")  # a 200 must be marked no_answer
    with pytest.raises(ValueError):
        errors.HttpMapping(404, "x", no_answer=True)
    with pytest.raises(ValueError):
        errors.HttpMapping(500, "")


# ---------- registration outcomes ----------


def test_every_registration_outcome_is_handled():
    for outcome in RegistrationOutcome:
        mapping = errors.map_registration_outcome(outcome)
        assert mapping is None or mapping.status_code == 409


def test_registration_conflicts_are_409_and_the_rest_go_on_to_the_pipeline():
    assert (
        errors.map_registration_outcome(
            RegistrationOutcome.KEY_REUSED_DIFFERENT_REQUEST
        )
        == errors.KEY_REUSED
    )
    assert (
        errors.map_registration_outcome(RegistrationOutcome.IN_PROGRESS_REPLAY)
        == errors.IN_PROGRESS
    )
    for outcome in (
        RegistrationOutcome.CREATED,
        RegistrationOutcome.SUCCEEDED_REPLAY,
        RegistrationOutcome.FAILED_REPLAY,
    ):
        assert errors.map_registration_outcome(outcome) is None


def test_the_two_conflicts_have_different_public_text():
    assert errors.KEY_REUSED.detail != errors.IN_PROGRESS.detail


# ---------- pipeline outcomes ----------


def test_every_pipeline_outcome_is_handled():
    for outcome in PipelineOutcome:
        mapping = errors.map_pipeline_outcome(outcome, codes.INTERNAL_ERROR)
        assert mapping is None or isinstance(mapping, errors.HttpMapping)


def test_answers_map_to_none():
    assert errors.map_pipeline_outcome(PipelineOutcome.ANSWERED) is None
    assert errors.map_pipeline_outcome(PipelineOutcome.REPLAYED_SUCCESS) is None


def test_in_progress_elsewhere_is_a_409():
    assert (
        errors.map_pipeline_outcome(PipelineOutcome.IN_PROGRESS_ELSEWHERE)
        == errors.IN_PROGRESS
    )


@pytest.mark.parametrize(
    "outcome",
    [PipelineOutcome.NOT_FOUND, PipelineOutcome.INCONSISTENT, PipelineOutcome.STOPPED],
)
def test_states_the_services_should_not_produce_are_a_generic_500(outcome):
    mapping = errors.map_pipeline_outcome(outcome)
    assert (mapping.status_code, mapping.detail) == (500, "Internal server error")


@pytest.mark.parametrize(
    "outcome", [PipelineOutcome.FAILED, PipelineOutcome.REPLAYED_FAILURE]
)
@pytest.mark.parametrize("code", sorted(EXPECTED_BY_CODE))
def test_a_failure_maps_through_its_stored_error_code(outcome, code):
    assert errors.map_pipeline_outcome(outcome, code) == errors.ERROR_CODE_MAPPING[code]


@pytest.mark.parametrize(
    "outcome", [PipelineOutcome.FAILED, PipelineOutcome.REPLAYED_FAILURE]
)
def test_a_failure_without_a_code_is_a_generic_500(outcome):
    assert errors.map_pipeline_outcome(outcome, None) == errors.INTERNAL_ERROR


# ---------- independence ----------


def test_the_module_imports_no_fastapi_dependency_or_provider():
    program = (
        "import sys\n"
        "import app.api.chat_errors\n"
        "bad = [m for m in ('fastapi', 'groq', 'app.core.deps', 'app.api.chat_deps',"
        " 'app.rag.chat_provider_groq') if m in sys.modules]\n"
        "print(','.join(bad))\n"
    )
    done = subprocess.run(
        [sys.executable, "-c", program], capture_output=True, text=True, check=True
    )
    assert done.stdout.strip() == ""


# ---------- documented limitations, against the real C9 code ----------


class _Embedder:
    embedding_id = "emb"

    def __init__(self, error=None):
        self._error = error
        self.calls = 0

    def embed_query(self, text):
        self.calls += 1
        if self._error is not None:
            raise self._error
        vector = np.zeros(384, dtype=np.float32)
        vector[0] = 1.0
        return vector


def _register(db, owner, key="key-1"):
    result = register_request(db, owner, key, SHA, conversation_id=None)
    assert db.in_transaction() is False
    return result


def test_a_question_over_the_embedder_limit_is_http_500_not_422(db):
    # Documented limitation: EmbeddingInputTooLongError is persisted as internal_error (the
    # INVALID_INPUT kind is not stored), so it cannot be told apart from a server fault.
    owner = make_user("alice@example.com")
    registered = _register(db, owner)
    provider = ScriptedProvider([])
    embedder = _Embedder(error=EmbeddingInputTooLongError(0, 600))

    result = run_chat_pipeline(
        db,
        owner_id=owner,
        request_id=registered.request_id,
        question="a question the embedder refuses",
        provider=provider,
        settings=SETTINGS,
        embedder=embedder,
    )

    assert result.outcome is PipelineOutcome.FAILED
    assert result.error_code == codes.INTERNAL_ERROR
    assert result.failure_kind is FailureKind.INVALID_INPUT
    assert provider.calls == []
    mapping = errors.map_pipeline_outcome(result.outcome, result.error_code)
    assert (mapping.status_code, mapping.detail) == (500, "Internal server error")


def test_no_context_through_the_real_pipeline_is_a_200_no_answer_without_a_message(db):
    owner = make_user("alice@example.com")
    registered = _register(db, owner)
    provider = ScriptedProvider([])

    result = run_chat_pipeline(
        db,
        owner_id=owner,
        request_id=registered.request_id,
        question="nothing is indexed for this user",
        provider=provider,
        settings=SETTINGS,
        embedder=_Embedder(),
    )

    assert (result.outcome, result.error_code) == (
        PipelineOutcome.FAILED,
        codes.NO_CONTEXT,
    )
    mapping = errors.map_pipeline_outcome(result.outcome, result.error_code)
    assert (mapping.status_code, mapping.no_answer) == (200, True)
    assert provider.calls == []
    stored = rows(
        "SELECT status, error_code, conversation_id, user_message_id, assistant_message_id"
        " FROM chat_requests WHERE id = :i",
        i=registered.request_id,
    )
    assert stored == [("failed", codes.NO_CONTEXT, None, None, None)]


def test_a_stored_quota_exceeded_replays_as_429_for_the_same_key(db):
    # Documented limitation: the replay never consults the quota (or the clock), so the 429
    # stays after the UTC quota day resets. Only a new Idempotency-Key retries.
    owner = make_user("alice@example.com")
    registered = _register(db, owner)
    execute(
        "UPDATE chat_requests SET status = 'failed', error_code = :c, completed_at = now()"
        " WHERE id = :i",
        c=codes.QUOTA_EXCEEDED,
        i=registered.request_id,
    )

    again = _register(db, owner)
    assert again.outcome is RegistrationOutcome.FAILED_REPLAY
    assert again.request_id == registered.request_id
    assert errors.map_registration_outcome(again.outcome) is None

    provider = ScriptedProvider([])
    embedder = _Embedder()
    result = run_chat_pipeline(
        db,
        owner_id=owner,
        request_id=again.request_id,
        question="same question",
        provider=provider,
        settings=SETTINGS,
        embedder=embedder,
    )

    assert result.outcome is PipelineOutcome.REPLAYED_FAILURE
    assert result.error_code == codes.QUOTA_EXCEEDED
    assert (provider.calls, embedder.calls) == ([], 0)
    assert (
        errors.map_pipeline_outcome(result.outcome, result.error_code).status_code
        == 429
    )

    # A new key is a new request: it is registered afresh.
    fresh = _register(db, owner, key="key-2")
    assert fresh.outcome is RegistrationOutcome.CREATED
    assert fresh.request_id != registered.request_id


def test_the_same_key_with_a_different_request_is_a_409(db):
    owner = make_user("alice@example.com")
    _register(db, owner)
    other = register_request(db, owner, "key-1", "b" * 64, conversation_id=None)
    assert other.outcome is RegistrationOutcome.KEY_REUSED_DIFFERENT_REQUEST
    assert errors.map_registration_outcome(other.outcome).status_code == 409
