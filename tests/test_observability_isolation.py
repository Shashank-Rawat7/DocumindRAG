"""O1.5: observability stays isolated from the application and from other users.

Three things are pinned, all through the real application and the real database:

1. Two users calling ``/ask`` each get events that carry only their own identifiers.
2. Endpoints other than ``/ask`` work the same whether recording is off, on or misconfigured,
   and never produce a ``chat_ask`` event (they do not ask for a recorder at all).
3. An invalid ``OBSERVABILITY_JSONL_PATH`` leaves the application and its endpoints working and
   has no file-system side effect.

Nothing here changes how recording is configured or wired. The embedder, the provider and the
readiness check are replaced the same way as in tests/test_chat_api.py; pytest fixtures are
module-local, so the fakes are defined again and the plain helpers are imported.
"""

import json
from types import SimpleNamespace

import pytest
from fastapi.testclient import TestClient

from app.api import chat as chat_api
from app.api import chat_deps
from app.core.observability_config import (
    ENV_JSONL_PATH,
    ObservabilityConfigError,
    _reset_recorder_cache,
    get_recorder,
)
from app.main import app
from app.rag.chat_provider import completed
from tests.chat_fakes import ScriptedProvider
from tests.chat_pipeline_db import rows
from tests.test_chat_api import (
    ANSWER,
    SETTINGS,
    USAGE,
    FakeEmbedder,
    _Provider,
    ask,
    make_world,
    user_id,
)

ALICE = "alice@example.com"
BOB = "bob@example.com"
NON_ASK_ENDPOINTS = ("/api/v1/documents", "/api/v1/conversations")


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
def recorder_requests(monkeypatch):
    """Counts how often the endpoint asks for a recorder, and still returns the real one."""
    calls = []

    def counting():
        calls.append(1)
        return get_recorder()

    monkeypatch.setattr(chat_api, "get_recorder", counting)
    return calls


def enable_recording(monkeypatch, path):
    monkeypatch.setenv(ENV_JSONL_PATH, str(path))
    _reset_recorder_cache()


def read_events(path):
    if not path.exists():
        return []
    return [json.loads(line) for line in path.read_text("utf-8").splitlines()]


def answer_once(wired, api, headers, **body):
    wired.provider._script.append(completed(ANSWER, USAGE))
    response = ask(api, headers, **body)
    assert response.status_code == 200, response.text
    return response


# ---------------------------------------------------------------- 1. two users


def test_each_users_events_carry_only_that_users_identifiers(
    api, wired, make_user, tmp_path, monkeypatch
):
    alice, bob = make_user(ALICE), make_user(BOB)
    alice_id, bob_id = user_id(ALICE), user_id(BOB)
    make_world(alice_id)
    make_world(bob_id)
    log = tmp_path / "events.jsonl"
    enable_recording(monkeypatch, log)

    # The same key and the same question for both users: any mix-up would show as a replay.
    first_alice = answer_once(wired, api, alice)
    first_bob = answer_once(wired, api, bob)
    replay_bob = ask(api, bob)  # Bob's own replay of his own request
    assert replay_bob.status_code == 200

    calls = [
        ("alice", alice_id, first_alice, "answered"),
        ("bob", bob_id, first_bob, "answered"),
        ("bob", bob_id, replay_bob, "replayed_success"),
    ]
    events = read_events(log)
    assert len(events) == len(calls)

    chat_request_owner = dict(rows("SELECT id, owner_id FROM chat_requests"))
    conversation_owner = dict(rows("SELECT id, owner_id FROM conversations"))
    assert len(chat_request_owner) == 2  # one request per user: Bob never replayed Alice's

    for event, (name, owner, response, outcome) in zip(events, calls, strict=True):
        assert event["owner_id"] == owner, name
        assert event["outcome"] == outcome, name
        assert event["http_request_id"] == response.headers["X-Request-ID"], name
        assert event["conversation_id"] == response.json()["conversation_id"], name
        # What the event points at really belongs to the user the event names.
        assert chat_request_owner[event["chat_request_id"]] == owner, name
        assert conversation_owner[event["conversation_id"]] == owner, name

    alice_event, bob_event, bob_replay_event = events
    assert alice_event["chat_request_id"] != bob_event["chat_request_id"]
    assert alice_event["conversation_id"] != bob_event["conversation_id"]
    assert bob_replay_event["chat_request_id"] == bob_event["chat_request_id"]
    assert bob_replay_event["conversation_id"] == bob_event["conversation_id"]
    assert len({event["http_request_id"] for event in events}) == len(events)

    text = log.read_text("utf-8")
    assert "@example.com" not in text  # identifiers only, never an email address


def test_a_refused_cross_user_request_records_nothing_for_either_user(
    api, wired, make_user, tmp_path, monkeypatch
):
    alice, bob = make_user(ALICE), make_user(BOB)
    alice_id, bob_id = user_id(ALICE), user_id(BOB)
    make_world(alice_id)
    make_world(bob_id)
    log = tmp_path / "events.jsonl"
    enable_recording(monkeypatch, log)
    bobs = answer_once(wired, api, bob).json()["conversation_id"]
    assert len(read_events(log)) == 1

    # Alice names Bob's conversation: the ownership dependency refuses it before the body runs.
    refused = ask(api, alice, key="key-2", conversation_id=bobs)
    assert refused.status_code == 404

    events = read_events(log)
    assert len(events) == 1  # still only Bob's own event
    assert events[0]["owner_id"] == bob_id
    assert alice_id not in {event["owner_id"] for event in events}


# ---------------------------------------------------------------- 2. other endpoints


@pytest.mark.parametrize("state", ["disabled", "enabled", "invalid"])
@pytest.mark.parametrize("path", NON_ASK_ENDPOINTS)
def test_other_endpoints_work_and_never_record(
    path, state, api, make_user, tmp_path, monkeypatch, recorder_requests
):
    headers = make_user(ALICE)
    make_world(user_id(ALICE))
    log = tmp_path / "events.jsonl"
    elsewhere = tmp_path / "cwd"
    elsewhere.mkdir()
    monkeypatch.chdir(elsewhere)
    if state == "enabled":
        enable_recording(monkeypatch, log)
    elif state == "invalid":
        enable_recording(monkeypatch, "relative/events.jsonl")

    response = api.get(path, headers=headers)

    assert response.status_code == 200, response.text
    assert isinstance(response.json(), list | dict)
    assert recorder_requests == []  # the endpoint never even asked for a recorder
    assert not log.exists()  # so no event, and no file
    assert list(elsewhere.iterdir()) == []  # a relative path did not turn into a real one


def test_the_documents_list_shows_only_the_callers_documents_with_recording_on(
    api, make_user, tmp_path, monkeypatch
):
    alice, bob = make_user(ALICE), make_user(BOB)
    alice_document = make_world(user_id(ALICE))
    bob_document = make_world(user_id(BOB))
    enable_recording(monkeypatch, tmp_path / "events.jsonl")

    alice_ids = [item["id"] for item in api.get("/api/v1/documents", headers=alice).json()]
    bob_ids = [item["id"] for item in api.get("/api/v1/documents", headers=bob).json()]
    assert alice_ids == [alice_document]
    assert bob_ids == [bob_document]


# ---------------------------------------------------------------- 3. invalid configuration


def invalid_value(kind, base):
    return {
        "relative": "relative/events.jsonl",
        "bare name": "events.jsonl",
        "double quote": f'{base}/bad"name.jsonl',
        "directory": f"{base}/directory/",
    }[kind]


@pytest.mark.parametrize("kind", ["relative", "bare name", "double quote", "directory"])
def test_an_invalid_path_leaves_the_application_working_and_touches_no_file(
    kind, wired, make_user, tmp_path, monkeypatch
):
    headers = make_user(ALICE)
    make_world(user_id(ALICE))
    elsewhere = tmp_path / "cwd"
    elsewhere.mkdir()
    monkeypatch.chdir(elsewhere)
    value = invalid_value(kind, tmp_path)
    enable_recording(monkeypatch, value)
    before = sorted(path.name for path in tmp_path.iterdir())

    # The premise: this value really is rejected by the existing configuration rules.
    with pytest.raises(ObservabilityConfigError):
        get_recorder()

    # The application starts and serves with it (startup runs inside this block).
    with TestClient(app, raise_server_exceptions=False) as started:
        assert started.get("/api/v1/documents", headers=headers).status_code == 200
        assert started.get("/api/v1/conversations", headers=headers).status_code == 200

        # /ask is the one endpoint that asks for a recorder: it must still answer normally.
        wired.provider._script.append(completed(ANSWER, USAGE))
        answered = ask(started, headers)
        assert answered.status_code == 200, answered.text
        assert answered.json()["status"] == "answered"

    # Nothing was created: not in the working directory, not next to the temporary files.
    assert list(elsewhere.iterdir()) == []
    assert sorted(path.name for path in tmp_path.iterdir()) == before
    assert not (tmp_path / "events.jsonl").exists()
