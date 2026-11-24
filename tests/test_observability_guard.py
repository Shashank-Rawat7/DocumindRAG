"""O1.4: the recorder and the LangSmith tracing guard, end to end through POST /api/v1/ask.

These tests use the REAL guard (``get_ready_chat_settings`` / ``assert_tracing_disabled``): the
chat settings come from the process environment, exactly as in production. Only the embedder and
the provider (the two outside collaborators) are replaced. Pytest fixtures are module-local, so
the fakes are defined again here and the plain helpers are imported from the C10.4 tests.

What is pinned: a tracing refusal happens before the endpoint body, so it records nothing and
creates no file; enabling the recorder does not weaken the guard; recording does not touch the
environment; neither the configured path nor a tracing variable name or value appears in an
event or in the observability logs. The guard itself is covered in
tests/test_chat_readiness.py and is unchanged.
"""

import os
from types import SimpleNamespace

import pytest
from fastapi.testclient import TestClient

from app.api import chat_deps
from app.api.chat_errors import CHAT_UNAVAILABLE
from app.core.chat_readiness import TRACING_ENV_VARS, reset_chat_settings_cache
from app.core.observability_config import ENV_JSONL_PATH, _reset_recorder_cache
from app.main import app
from tests.chat_fakes import ScriptedProvider
from tests.chat_pipeline_db import rows
from tests.test_chat_api import (
    ANSWER,
    FakeEmbedder,
    _Provider,
    answered,
    ask,
    make_world,
    user_id,
)

CHAT_ENV = {"CHAT_DAILY_TOKEN_LIMIT": "100000", "GROQ_API_KEY": "gsk_test_not_a_real_key"}
LIBRARY_VARS_PREFIXES = ("LANGSMITH", "LANGCHAIN")


@pytest.fixture(autouse=True)
def _ready_chat_without_tracing(monkeypatch):
    """Valid chat settings in the environment, no tracing variable, clean caches around each test."""
    from langsmith import utils

    for name in TRACING_ENV_VARS:
        monkeypatch.delenv(name, raising=False)
    for name, value in CHAT_ENV.items():
        monkeypatch.setenv(name, value)
    monkeypatch.delenv("CHAT_MODEL", raising=False)
    reset_chat_settings_cache()
    utils.get_env_var.cache_clear()  # the library caches its environment reads
    yield
    reset_chat_settings_cache()
    utils.get_env_var.cache_clear()


@pytest.fixture
def wired(monkeypatch):
    """The embedder and provider fakes only. The readiness check is deliberately NOT replaced."""
    shared = ScriptedProvider([])
    monkeypatch.setattr(chat_deps, "get_embedder", lambda: FakeEmbedder())
    monkeypatch.setattr(chat_deps, "create_chat_provider", lambda settings: _Provider(shared))
    return SimpleNamespace(provider=shared)


@pytest.fixture
def api():
    return TestClient(app, raise_server_exceptions=False)


@pytest.fixture
def alice(auth_headers):
    return user_id()


@pytest.fixture
def jsonl(tmp_path, monkeypatch):
    """Recording on, to a file that does not exist yet."""
    path = tmp_path / "events.jsonl"
    monkeypatch.setenv(ENV_JSONL_PATH, str(path))
    _reset_recorder_cache()
    return path


def tracing_related_environment():
    return {
        name: value
        for name, value in os.environ.items()
        if name in TRACING_ENV_VARS
        or name == ENV_JSONL_PATH
        or name.startswith(LIBRARY_VARS_PREFIXES)
    }


@pytest.mark.parametrize("name", TRACING_ENV_VARS)
def test_tracing_enabled_is_the_fixed_503_and_records_nothing(
    name, api, wired, auth_headers, alice, jsonl, monkeypatch
):
    make_world(alice)
    monkeypatch.setenv(name, "true")
    response = ask(api, auth_headers)
    assert response.status_code == 503
    assert response.json() == {"detail": CHAT_UNAVAILABLE.detail}
    assert not jsonl.exists()  # no event, and the file was never created
    assert wired.provider.calls == []
    assert rows("SELECT count(*) FROM chat_requests")[0][0] == 0  # the body never ran


def test_a_file_that_already_exists_is_left_untouched_by_a_tracing_refusal(
    api, wired, auth_headers, alice, jsonl, monkeypatch
):
    jsonl.write_bytes(b"")
    monkeypatch.setenv("LANGSMITH_TRACING", "true")
    assert ask(api, auth_headers).status_code == 503
    assert jsonl.read_bytes() == b""


def test_tracing_disabled_and_recording_enabled_records_the_answer(
    api, wired, auth_headers, alice, jsonl
):
    make_world(alice)
    response = answered(wired, api, auth_headers)
    assert response.json()["assistant_message"]["content"] == ANSWER
    lines = jsonl.read_text("utf-8").splitlines()
    assert len(lines) == 1
    assert '"outcome":"answered"' in lines[0]
    assert '"http_status":200' in lines[0]


def test_the_refusal_is_the_same_with_or_without_recording(
    api, wired, auth_headers, alice, tmp_path, monkeypatch
):
    monkeypatch.setenv("LANGCHAIN_TRACING_V2", "true")
    without = ask(api, auth_headers)
    monkeypatch.setenv(ENV_JSONL_PATH, str(tmp_path / "events.jsonl"))
    _reset_recorder_cache()
    with_recording = ask(api, auth_headers)
    assert (with_recording.status_code, with_recording.json()) == (
        without.status_code,
        without.json(),
    )
    assert without.status_code == 503


def test_recording_does_not_change_the_tracing_environment(
    api, wired, auth_headers, alice, jsonl
):
    from langsmith import utils

    make_world(alice)
    before = tracing_related_environment()
    answered(wired, api, auth_headers)
    assert jsonl.exists()
    assert tracing_related_environment() == before
    assert utils.tracing_is_enabled() is not True  # nothing switched tracing on


# Distinctive, non-secret values for three of the four variables. The installed LangSmith turns
# tracing on only for the exact string "true" (and the guard also for "1"), so these keep tracing
# off and the requests that carry them run normally. They stand in for "a tracing configuration
# value" that must never be recorded or logged.
#
# LANGCHAIN_TRACING cannot take such a value. langchain_core treats ANY value of it that is not
# "", "0", "false" or "False" as the legacy V1 tracer and raises "Tracing using LangChainTracerV1
# is no longer supported" (callbacks/manager.py), which would turn the request into a 500. So it is
# set to "false" (disabled for both the guard and LangChain). "false" appears in every event
# ("replayed":false), so no leak check by value is possible for this one variable; its NAME is
# still checked everywhere.
SENTINELS = {
    "LANGSMITH_TRACING": "sentinel-value-ls-tracing-7c1f",
    "LANGSMITH_TRACING_V2": "sentinel-value-ls-tracing-v2-4b9e",
    "LANGCHAIN_TRACING_V2": "sentinel-value-lc-tracing-v2-e803",
}
DISABLED_LEGACY_VALUE = {"LANGCHAIN_TRACING": "false"}
OBSERVABILITY_LOG_PREFIXES = ("jsonl recorder", "chat ask recording")


def observability_log_text(caplog):
    """Only the lines the recorder and the endpoint's recording code write."""
    return "\n".join(
        record.getMessage()
        for record in caplog.records
        if record.getMessage().startswith(OBSERVABILITY_LOG_PREFIXES)
    )


def test_neither_the_path_nor_a_tracing_variable_is_recorded_or_logged(
    api, wired, auth_headers, alice, jsonl, tmp_path, monkeypatch, caplog
):
    from langsmith import utils

    configured = {**SENTINELS, **DISABLED_LEGACY_VALUE}
    assert set(configured) == set(TRACING_ENV_VARS)  # all four variables, none forgotten
    for name, value in configured.items():
        monkeypatch.setenv(name, value)
    utils.get_env_var.cache_clear()
    make_world(alice)
    caplog.set_level("DEBUG")
    answered(wired, api, auth_headers)  # recorded: none of these values enables tracing

    # A failing recorder logs too: point it at a directory that does not exist.
    broken = tmp_path / "missing-directory" / "events.jsonl"
    monkeypatch.setenv(ENV_JSONL_PATH, str(broken))
    _reset_recorder_cache()
    # A replay: the recorder cannot write, and logs the exception class only.
    assert ask(api, auth_headers).status_code == 200
    assert not broken.exists()

    # And a tracing refusal, with an enabling value ("true" cannot be told apart from event
    # content, so for this request the variable names are what is checked).
    monkeypatch.setenv(ENV_JSONL_PATH, str(jsonl))
    _reset_recorder_cache()
    monkeypatch.setenv("LANGSMITH_TRACING", "true")
    assert ask(api, auth_headers).status_code == 503

    events = jsonl.read_text("utf-8")
    observability_logs = observability_log_text(caplog)
    assert events.count("\n") == 1  # the one answer; neither the replay nor the refusal wrote
    assert observability_logs  # the failing recorder did log something to check
    assert "jsonl recorder failed: FileNotFoundError" in observability_logs  # class name only

    for label, text in (("events", events), ("observability logs", observability_logs)):
        for name in TRACING_ENV_VARS:
            assert name not in text, f"{name} found in {label}"
        for value in SENTINELS.values():
            assert value not in text, f"a tracing value found in {label}"
        for location in (jsonl, broken, tmp_path, jsonl.parent, broken.parent):
            assert str(location) not in text, f"a path found in {label}"
    assert str(tmp_path) not in caplog.text  # and in no log line at all
