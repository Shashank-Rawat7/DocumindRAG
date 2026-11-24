"""O1.3 tests: POST /api/v1/ask records one metadata-only ``chat_ask`` event per body entry.

The real application, pipeline and database, with the same three fakes as tests/test_chat_api.py
(embedder, provider, readiness). Pytest fixtures are module-local, so ``wired``, ``api`` and
``alice`` are defined again here; the plain helpers are imported. Recording goes to a file under
``tmp_path`` (via the environment variable) or to a spy that replaces ``get_recorder``.
"""

import json
import re
from types import SimpleNamespace

import pytest
from fastapi import HTTPException
from fastapi.testclient import TestClient

from app.api import chat as chat_api
from app.api import chat_deps
from app.api.chat_errors import IN_PROGRESS, KEY_REUSED, NOT_FOUND, map_error_code
from app.core.jsonl_recorder import validate_event
from app.core.observability_config import ENV_JSONL_PATH, _reset_recorder_cache
from app.core.rate_limit import limiter
from app.main import app
from app.rag import chat_error_codes as codes
from app.rag.chat_provider import unusable
from tests.chat_fakes import ScriptedProvider
from tests.chat_pipeline_db import add_attempt, execute, rows, snapshot
from tests.test_chat_api import (
    ANSWER,
    QUESTION,
    SETTINGS,
    FakeEmbedder,
    _Provider,
    answered,
    ask,
    fail_request,
    make_world,
    register,
    user_id,
)

SCHEMA_FIELDS = {
    "event",
    "http_request_id",
    "chat_request_id",
    "owner_id",
    "conversation_id",
    "outcome",
    "error_code",
    "failure_kind",
    "replayed",
    "http_status",
    "duration_ms",
}


@pytest.fixture
def wired(monkeypatch):
    shared = ScriptedProvider([])
    monkeypatch.setattr(chat_deps, "get_embedder", lambda: FakeEmbedder())
    monkeypatch.setattr(chat_deps, "create_chat_provider", lambda settings: _Provider(shared))
    monkeypatch.setattr(chat_deps, "get_ready_chat_settings", lambda: SETTINGS)
    return SimpleNamespace(provider=shared)


@pytest.fixture
def api():
    return TestClient(app, raise_server_exceptions=False)


@pytest.fixture
def alice(auth_headers):
    return user_id()


@pytest.fixture
def log(tmp_path, monkeypatch):
    path = tmp_path / "events.jsonl"
    monkeypatch.setenv(ENV_JSONL_PATH, str(path))
    _reset_recorder_cache()

    def events():
        if not path.exists():
            return []
        return [json.loads(line) for line in path.read_text("utf-8").splitlines()]

    return SimpleNamespace(path=path, events=events)


class SpyRecorder:
    def __init__(self, result=True, error=None):
        self.calls = []
        self._result = result
        self._error = error

    def record(self, event):
        self.calls.append(dict(event))
        if self._error is not None:
            raise self._error
        return self._result


@pytest.fixture
def spy(monkeypatch):
    recorder = SpyRecorder()
    monkeypatch.setattr(chat_api, "get_recorder", lambda: recorder)
    return recorder


def one(log):
    events = log.events()
    assert len(events) == 1
    return events[0]


def chat_request_ids():
    return [r[0] for r in rows("SELECT id FROM chat_requests ORDER BY id")]


# ---------------------------------------------------------------- outcomes


def test_an_answer_is_recorded_once_with_the_ids_and_the_real_status(
    api, wired, auth_headers, alice, log
):
    make_world(alice)
    response = answered(wired, api, auth_headers)
    event = one(log)
    assert event["event"] == "chat_ask"
    assert event["schema_version"] == 1
    assert event["http_request_id"] == response.headers["X-Request-ID"]
    assert event["chat_request_id"] == chat_request_ids()[0]
    assert event["owner_id"] == alice
    assert event["conversation_id"] == response.json()["conversation_id"]
    assert event["outcome"] == "answered"
    assert (event["error_code"], event["failure_kind"]) == (None, None)
    assert event["replayed"] is False
    assert event["http_status"] == 200
    assert event["duration_ms"] >= 0


def test_a_replayed_answer_is_recorded_as_replayed_success(
    api, wired, auth_headers, alice, log
):
    make_world(alice)
    answered(wired, api, auth_headers)
    ask(api, auth_headers)
    first, second = log.events()
    assert (second["outcome"], second["replayed"], second["http_status"]) == (
        "replayed_success",
        True,
        200,
    )
    assert second["chat_request_id"] == first["chat_request_id"]
    assert second["http_request_id"] != first["http_request_id"]


def test_no_context_is_a_failed_outcome_with_its_code_and_a_200(
    api, wired, auth_headers, alice, log
):
    response = ask(api, auth_headers)  # nothing is indexed
    assert response.json()["status"] == "no_answer"
    event = one(log)
    assert event["outcome"] == "failed"
    assert event["error_code"] == codes.NO_CONTEXT
    assert event["failure_kind"] is None
    assert event["http_status"] == 200
    assert event["conversation_id"] is None


def test_a_provider_failure_is_recorded_with_its_code_and_mapped_status(
    api, wired, auth_headers, alice, log
):
    make_world(alice)
    wired.provider._script.append(unusable())
    response = ask(api, auth_headers)
    assert response.status_code == 502
    event = one(log)
    assert event["outcome"] == "failed"
    assert event["error_code"] == codes.INVALID_RESPONSE
    assert event["http_status"] == map_error_code(codes.INVALID_RESPONSE).status_code
    assert event["replayed"] is False


def test_a_failed_replay_is_recorded_as_replayed_failure(
    api, wired, auth_headers, alice, log
):
    registered = register(alice)
    fail_request(registered.request_id, codes.QUOTA_EXCEEDED)
    response = ask(api, auth_headers)
    event = one(log)
    assert event["outcome"] == "replayed_failure"
    assert event["error_code"] == codes.QUOTA_EXCEEDED
    assert event["replayed"] is True
    assert event["http_status"] == response.status_code
    assert event["chat_request_id"] == registered.request_id


def test_a_live_attempt_is_recorded_as_in_progress_elsewhere(
    api, wired, auth_headers, alice, log
):
    make_world(alice)
    registered = register(alice)
    add_attempt(registered.request_id, "running")
    response = ask(api, auth_headers)
    assert (response.status_code, response.json()) == (409, {"detail": IN_PROGRESS.detail})
    event = one(log)
    assert event["outcome"] == "in_progress_elsewhere"
    assert event["http_status"] == 409
    assert event["chat_request_id"] == registered.request_id


def test_a_key_reused_for_another_request_is_registration_refused(
    api, wired, auth_headers, alice, log
):
    make_world(alice)
    answered(wired, api, auth_headers)
    response = ask(api, auth_headers, question="A different question?")
    assert (response.status_code, response.json()) == (409, {"detail": KEY_REUSED.detail})
    first, refused = log.events()
    assert first["outcome"] == "answered"
    assert refused["outcome"] == "registration_refused"
    assert refused["chat_request_id"] is None
    assert refused["replayed"] is False
    assert refused["http_status"] == 409
    assert (refused["error_code"], refused["failure_kind"]) == (None, None)


def test_an_unresolvable_read_back_keeps_the_pipeline_outcome_and_the_404(
    api, wired, auth_headers, alice, log
):
    make_world(alice)
    first = answered(wired, api, auth_headers).json()
    execute("DELETE FROM conversations WHERE id = :i", i=first["conversation_id"])
    replay = ask(api, auth_headers)  # same key, same body: enters the body
    assert (replay.status_code, replay.json()) == (404, {"detail": NOT_FOUND.detail})
    answered_event, replay_event = log.events()
    assert answered_event["http_status"] == 200
    assert replay_event["outcome"] == "replayed_success"
    assert replay_event["replayed"] is True
    assert replay_event["http_status"] == 404


# ---------------------------------------------------------------- unhandled exceptions


def test_an_unhandled_exception_after_registration_keeps_the_request_id(
    api, wired, auth_headers, alice, log, monkeypatch
):
    def boom(*args, **kwargs):
        raise RuntimeError("secret detail that must not be recorded")

    monkeypatch.setattr(chat_api, "run_chat_pipeline", boom)
    response = ask(api, auth_headers)
    assert response.status_code == 500  # the existing handler's fixed answer, unchanged
    event = one(log)
    assert event["outcome"] == "unhandled_exception"
    assert event["http_status"] == 500
    assert event["chat_request_id"] == chat_request_ids()[0]
    assert (event["error_code"], event["failure_kind"]) == (None, None)
    assert event["replayed"] is False
    assert "secret" not in log.path.read_text("utf-8")
    assert "RuntimeError" not in log.path.read_text("utf-8")


def test_an_unhandled_exception_before_registration_has_no_request_id(
    api, wired, auth_headers, alice, log, monkeypatch
):
    def boom(*args, **kwargs):
        raise RuntimeError("boom")

    monkeypatch.setattr(chat_api, "register_request", boom)
    assert ask(api, auth_headers).status_code == 500
    event = one(log)
    assert event["outcome"] == "unhandled_exception"
    assert event["chat_request_id"] is None


def test_an_unexpected_http_exception_is_recorded_with_its_own_status(
    api, wired, auth_headers, alice, log, monkeypatch
):
    def teapot(*args, **kwargs):
        raise HTTPException(status_code=418, detail="secret teapot text")

    monkeypatch.setattr(chat_api, "register_request", teapot)
    response = ask(api, auth_headers)
    assert response.status_code == 418
    event = one(log)
    assert event["outcome"] == "unhandled_exception"
    assert event["http_status"] == 418
    assert event["chat_request_id"] is None
    assert (event["error_code"], event["failure_kind"]) == (None, None)
    assert "teapot" not in log.path.read_text("utf-8")


def test_the_original_exception_propagates_unchanged(
    wired, auth_headers, alice, log, monkeypatch
):
    original = RuntimeError("original")

    def boom(*args, **kwargs):
        raise original

    monkeypatch.setattr(chat_api, "run_chat_pipeline", boom)
    with TestClient(app, raise_server_exceptions=True) as raising, pytest.raises(
        RuntimeError
    ) as caught:
        ask(raising, auth_headers)
    assert caught.value is original
    assert one(log)["outcome"] == "unhandled_exception"


# ---------------------------------------------------------------- contract of the event


def test_the_attempt_passes_exactly_the_schema_fields_and_validates(
    api, wired, auth_headers, alice, spy
):
    make_world(alice)
    answered(wired, api, auth_headers)
    assert len(spy.calls) == 1
    event = spy.calls[0]
    assert set(event) == SCHEMA_FIELDS
    assert "schema_version" not in event
    assert "recorded_at" not in event
    validate_event(event)


def test_no_prompt_answer_or_email_reaches_the_file(
    api, wired, auth_headers, alice, log
):
    make_world(alice)
    answered(wired, api, auth_headers)
    text = log.path.read_text("utf-8")
    assert QUESTION not in text
    assert ANSWER not in text
    assert "alice@example.com" not in text
    assert "chunk number" not in text
    assert re.fullmatch(r"\{[^\n]*\}\n", text)


def test_one_attempt_per_call_including_replays_and_failures(
    api, wired, auth_headers, alice, spy
):
    make_world(alice)
    answered(wired, api, auth_headers)
    ask(api, auth_headers)
    ask(api, auth_headers, question="Another question?")
    assert len(spy.calls) == 3


# ---------------------------------------------------------------- isolation


def test_recording_is_off_by_default_and_the_response_is_normal(
    api, wired, auth_headers, alice, tmp_path
):
    make_world(alice)
    assert answered(wired, api, auth_headers).json()["status"] == "answered"
    assert list(tmp_path.glob("*.jsonl")) == []


def test_a_bad_configuration_never_breaks_ask(
    api, wired, auth_headers, alice, monkeypatch
):
    monkeypatch.setenv(ENV_JSONL_PATH, "relative/events.jsonl")  # invalid: not absolute
    _reset_recorder_cache()
    make_world(alice)
    assert answered(wired, api, auth_headers).json()["status"] == "answered"


@pytest.mark.parametrize(
    "recorder",
    [SpyRecorder(result=False), SpyRecorder(error=RuntimeError("recorder down"))],
    ids=["returns-false", "raises"],
)
def test_a_failing_recorder_changes_nothing_and_is_not_retried(
    api, wired, auth_headers, alice, monkeypatch, recorder
):
    make_world(alice)
    reference = answered(wired, api, auth_headers).json()
    after_reference = snapshot()

    recorder.calls.clear()
    monkeypatch.setattr(chat_api, "get_recorder", lambda: recorder)
    replay = ask(api, auth_headers)
    assert replay.status_code == 200
    assert replay.json() == {**reference, "replayed": True}
    assert snapshot() == after_reference
    assert len(recorder.calls) == 1  # one attempt, no retry


def test_a_failing_get_recorder_changes_nothing(
    api, wired, auth_headers, alice, monkeypatch
):
    def broken():
        raise RuntimeError("cannot build")

    monkeypatch.setattr(chat_api, "get_recorder", broken)
    make_world(alice)
    assert answered(wired, api, auth_headers).json()["status"] == "answered"


# ---------------------------------------------------------------- the boundary


def test_requests_rejected_before_the_body_are_not_recorded(
    api, wired, auth_headers, alice, spy
):
    anonymous = api.post("/api/v1/ask", json={"question": QUESTION})
    assert anonymous.status_code == 401
    invalid = api.post(
        "/api/v1/ask", json={"question": ""}, headers={**auth_headers, "Idempotency-Key": "k"}
    )
    assert invalid.status_code == 422
    missing_key = api.post("/api/v1/ask", json={"question": QUESTION}, headers=auth_headers)
    assert missing_key.status_code == 422
    assert spy.calls == []


def test_a_rate_limited_request_is_not_recorded(api, wired, auth_headers, alice, spy):
    make_world(alice)
    limiter.enabled = True  # the autouse fixture turns it off and restores it afterwards
    statuses = [ask(api, auth_headers, key=f"k{i}").status_code for i in range(6)]
    assert statuses[-1] == 429
    assert len(spy.calls) == 5  # only the five that entered the body
