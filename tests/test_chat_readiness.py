"""C9.6: route-time chat readiness and the LangSmith fail-closed guard."""

import importlib.util
import os
import subprocess
import sys
import textwrap

import pytest

from app.core import chat_readiness
from app.core.chat_config import ChatConfigError, ChatSettings
from app.core.chat_readiness import (
    TRACING_ENV_VARS,
    ChatTracingEnabledError,
    assert_tracing_disabled,
    get_ready_chat_settings,
    reset_chat_settings_cache,
    tracing_enabled_variables,
)
from app.core.config import Settings

SECRET = "gsk_test_SECRET_value_0123456789"
GOOD = {"CHAT_DAILY_TOKEN_LIMIT": "100000", "GROQ_API_KEY": SECRET}


@pytest.fixture(autouse=True)
def clean(monkeypatch, tmp_path):
    """No tracing variable, no chat variable, no .env and an empty cache around every test."""
    for name in (
        *TRACING_ENV_VARS,
        "CHAT_DAILY_TOKEN_LIMIT",
        "GROQ_API_KEY",
        "CHAT_MODEL",
        "CHAT_CONTEXTUALIZATION_ENABLED",
    ):
        monkeypatch.delenv(name, raising=False)
    # No test creates this file, so Settings never reads the repository's .env here.
    monkeypatch.setitem(Settings.model_config, "env_file", str(tmp_path / ".env"))
    reset_chat_settings_cache()
    yield
    reset_chat_settings_cache()


@pytest.fixture
def chat_env(monkeypatch):
    for name, value in GOOD.items():
        monkeypatch.setenv(name, value)


@pytest.fixture
def langsmith_state():
    """Reset the library's cached environment reads around a test that changes them."""
    from langsmith import utils

    utils.get_env_var.cache_clear()
    yield utils
    utils.get_env_var.cache_clear()


# ---------------------------------------------------------------- settings and the cache


def test_valid_settings_are_returned(chat_env):
    settings = get_ready_chat_settings()
    assert isinstance(settings, ChatSettings)
    assert settings.daily_token_limit == 100000
    assert settings.groq_api_key.get_secret_value() == SECRET


def test_missing_settings_are_refused_with_every_problem_named():
    with pytest.raises(ChatConfigError) as excinfo:
        get_ready_chat_settings()
    message = str(excinfo.value)
    assert "CHAT_DAILY_TOKEN_LIMIT" in message
    assert "GROQ_API_KEY" in message


def test_invalid_settings_are_refused_without_the_value(monkeypatch):
    monkeypatch.setenv("CHAT_DAILY_TOKEN_LIMIT", "12abc-secret")
    monkeypatch.setenv("GROQ_API_KEY", "bad key with spaces")
    with pytest.raises(ChatConfigError) as excinfo:
        get_ready_chat_settings()
    assert "12abc-secret" not in str(excinfo.value)
    assert "bad key" not in str(excinfo.value)


def test_a_successful_result_is_cached(chat_env, monkeypatch):
    first = get_ready_chat_settings()
    monkeypatch.setenv("CHAT_DAILY_TOKEN_LIMIT", "250000")
    monkeypatch.delenv("GROQ_API_KEY")
    assert get_ready_chat_settings() is first  # the environment is not read again


def test_the_cache_is_cleared_on_demand(chat_env, monkeypatch):
    first = get_ready_chat_settings()
    monkeypatch.setenv("CHAT_DAILY_TOKEN_LIMIT", "250000")
    reset_chat_settings_cache()
    second = get_ready_chat_settings()
    assert second is not first
    assert second.daily_token_limit == 250000


def test_a_failure_is_never_cached(monkeypatch):
    with pytest.raises(ChatConfigError):
        get_ready_chat_settings()
    for name, value in GOOD.items():
        monkeypatch.setenv(name, value)
    assert get_ready_chat_settings().daily_token_limit == 100000  # no reset needed


def test_reset_on_an_empty_cache_is_harmless():
    reset_chat_settings_cache()
    reset_chat_settings_cache()


# ---------------------------------------------------------------- the environment half


@pytest.mark.parametrize("name", TRACING_ENV_VARS)
@pytest.mark.parametrize("value", ["true", "True", "TRUE", "1"])
def test_a_truish_tracing_variable_is_refused(name, value):
    environ = {name: value}
    assert tracing_enabled_variables(environ) == (name,)
    with pytest.raises(ChatTracingEnabledError) as excinfo:
        assert_tracing_disabled(environ)
    assert name in str(excinfo.value)
    assert value not in str(excinfo.value).replace(name, "")


@pytest.mark.parametrize(
    "value", ["", " ", "false", "False", "0", "no", "off", "yes", "local"]
)
@pytest.mark.parametrize("name", TRACING_ENV_VARS)
def test_other_values_do_not_count_as_enabling(name, value):
    assert tracing_enabled_variables({name: value}) == ()
    assert_tracing_disabled({name: value})


def test_the_masked_combination_is_refused():
    """The library lets LANGCHAIN_TRACING_V2=false mask LANGSMITH_TRACING=true; we do not."""
    environ = {"LANGCHAIN_TRACING_V2": "false", "LANGSMITH_TRACING": "true"}
    assert tracing_enabled_variables(environ) == ("LANGSMITH_TRACING",)
    with pytest.raises(ChatTracingEnabledError):
        assert_tracing_disabled(environ)


def test_every_enabling_variable_is_named_and_no_value_is_leaked():
    environ = {
        "LANGSMITH_TRACING": "true",
        "LANGCHAIN_TRACING_V2": "1",
        "LANGSMITH_API_KEY": SECRET,
    }
    with pytest.raises(ChatTracingEnabledError) as excinfo:
        assert_tracing_disabled(environ)
    message = str(excinfo.value)
    assert "LANGSMITH_TRACING" in message and "LANGCHAIN_TRACING_V2" in message
    assert SECRET not in message


def test_the_tracing_error_is_a_chat_config_error():
    assert issubclass(ChatTracingEnabledError, ChatConfigError)


def test_the_two_variables_named_in_the_decision_are_covered():
    assert {"LANGSMITH_TRACING", "LANGCHAIN_TRACING_V2"} <= set(TRACING_ENV_VARS)


# ------------------------------------------------- agreement with the installed library


@pytest.mark.parametrize(
    "environ",
    [
        {"LANGSMITH_TRACING": "true"},
        {"LANGCHAIN_TRACING_V2": "true"},
        {"LANGSMITH_TRACING_V2": "true"},
        {"LANGCHAIN_TRACING": "true"},
    ],
)
def test_whenever_the_library_traces_the_guard_refuses(
    environ, monkeypatch, langsmith_state
):
    for name in TRACING_ENV_VARS:
        monkeypatch.delenv(name, raising=False)
    for name, value in environ.items():
        monkeypatch.setenv(name, value)
    langsmith_state.get_env_var.cache_clear()
    assert (
        langsmith_state.tracing_is_enabled() is True
    )  # what the installed library does
    with pytest.raises(ChatTracingEnabledError):
        assert_tracing_disabled()


def test_the_guard_refuses_a_library_tracing_context(langsmith_state):
    from langsmith import tracing_context

    assert_tracing_disabled()  # nothing enabled
    with (
        tracing_context(enabled=True),
        pytest.raises(ChatTracingEnabledError) as excinfo,
    ):
        assert_tracing_disabled()
    assert "context" in str(excinfo.value)


def test_a_library_that_cannot_answer_fails_closed(monkeypatch):
    import langsmith.utils as ls_utils

    def broken(*args, **kwargs):
        raise RuntimeError("boom " + SECRET)

    monkeypatch.setattr(ls_utils, "tracing_is_enabled", broken)
    with pytest.raises(ChatTracingEnabledError) as excinfo:
        assert_tracing_disabled()
    assert SECRET not in str(excinfo.value)
    assert "boom" not in str(excinfo.value)
    assert "cannot be used" in str(excinfo.value)


# ----------------------------------------------------- readiness = guard + settings


@pytest.mark.parametrize("name", ["LANGSMITH_TRACING", "LANGCHAIN_TRACING_V2"])
def test_tracing_refuses_even_with_valid_settings(name, chat_env, monkeypatch):
    monkeypatch.setenv(name, "true")
    with pytest.raises(ChatTracingEnabledError):
        get_ready_chat_settings()


def test_tracing_is_checked_on_every_call_not_only_the_first(chat_env, monkeypatch):
    get_ready_chat_settings()  # succeeds and caches
    monkeypatch.setenv("LANGSMITH_TRACING", "true")
    with pytest.raises(ChatTracingEnabledError):
        get_ready_chat_settings()
    monkeypatch.delenv("LANGSMITH_TRACING")
    assert get_ready_chat_settings().daily_token_limit == 100000


def test_tracing_wins_over_invalid_settings(monkeypatch):
    monkeypatch.setenv("LANGSMITH_TRACING", "true")
    with pytest.raises(ChatTracingEnabledError):
        get_ready_chat_settings()  # no chat variables at all


def test_the_guard_does_not_consult_or_change_chat_settings_when_given_an_environ():
    assert_tracing_disabled({})  # no chat variables needed for the guard alone


def test_the_secret_never_appears_in_any_message(chat_env, monkeypatch):
    monkeypatch.setenv("LANGSMITH_TRACING", "true")
    with pytest.raises(ChatTracingEnabledError) as excinfo:
        get_ready_chat_settings()
    assert SECRET not in str(excinfo.value)
    assert SECRET not in repr(get_settings_safely(monkeypatch))


def get_settings_safely(monkeypatch):
    monkeypatch.delenv("LANGSMITH_TRACING")
    return get_ready_chat_settings()


# ----------------------------------------------------------------- startup independence


def run_clean(code, **extra_env):
    env = {
        k: v
        for k, v in os.environ.items()
        if not k.startswith(("CHAT_", "GROQ_", "LANG"))
    }
    env.update(extra_env)
    return subprocess.run(
        [sys.executable, "-I", "-c", textwrap.dedent(code)],
        capture_output=True,
        text=True,
        env=env,
        cwd=os.getcwd(),
        check=False,
    )


def test_importing_the_module_needs_no_environment_and_loads_no_app_settings_or_langsmith():
    result = run_clean(
        """
        import sys
        sys.path.insert(0, ".")
        import app.core.chat_readiness
        loaded = [m for m in ("app.core.config", "app.core.database", "langsmith",
                              "langchain_core", "groq") if m in sys.modules]
        print(loaded)
        """
    )
    assert result.returncode == 0, result.stderr
    assert result.stdout.strip() == "[]"


def test_the_application_starts_without_chat_credentials():
    """Option (b): only live chat is refused; app startup never depends on Groq credentials."""
    result = run_clean(
        """
        import sys
        sys.path.insert(0, ".")
        from app.main import app
        print("started", app.title)
        """,
        DATABASE_URL="postgresql://u:p@localhost:1/x_test",
        SECRET_KEY="x" * 40,
        ENVIRONMENT="test",
    )
    assert result.returncode == 0, result.stderr
    assert result.stdout.startswith("started")


@pytest.fixture
def absent_langsmith(monkeypatch):
    """A process with no LangSmith package at all: find_spec finds none, nothing may import it."""
    real = importlib.util.find_spec

    def find_spec(name, *args, **kwargs):
        return None if name == "langsmith" else real(name, *args, **kwargs)

    monkeypatch.setattr(importlib.util, "find_spec", find_spec)
    for name in ("langsmith", "langsmith.utils"):
        monkeypatch.setitem(sys.modules, name, None)  # an import attempt would raise


@pytest.fixture
def broken_langsmith(monkeypatch):
    """LangSmith is installed (find_spec finds it) but its tracing utilities cannot be imported."""
    monkeypatch.setitem(sys.modules, "langsmith.utils", None)


# ------------------------------------------------ the four required library-state cases


@pytest.mark.parametrize(
    ("value", "enabled"),
    [
        ("true", True),
        ("TRUE", True),
        ("True", True),
        ("1", True),
        ("false", False),
        ("yes", False),
    ],
)
def test_genuinely_absent_langsmith_uses_the_environment_fallback(
    value, enabled, absent_langsmith
):
    assert bool(tracing_enabled_variables({"LANGSMITH_TRACING": value})) is enabled


def test_genuinely_absent_langsmith_in_a_clean_process_is_ready_to_chat(
    absent_langsmith, chat_env
):
    assert_tracing_disabled()
    assert get_ready_chat_settings().daily_token_limit == 100000


@pytest.mark.parametrize("name", TRACING_ENV_VARS)
def test_genuinely_absent_langsmith_still_refuses_an_enabled_variable(
    name, absent_langsmith, chat_env, monkeypatch
):
    monkeypatch.setenv(name, "true")
    with pytest.raises(ChatTracingEnabledError) as excinfo:
        get_ready_chat_settings()
    assert name in str(excinfo.value)


def test_an_installed_but_broken_langsmith_refuses_live_chat(broken_langsmith):
    with pytest.raises(ChatTracingEnabledError) as excinfo:
        assert_tracing_disabled()  # no variable set at all: the library is still consulted
    assert "cannot be used" in str(excinfo.value)


def test_a_broken_langsmith_does_not_fall_back_to_the_environment_rule(
    broken_langsmith,
):
    with pytest.raises(ChatTracingEnabledError) as excinfo:
        tracing_enabled_variables(
            {"LANGSMITH_TRACING": "false"}
        )  # fallback would say "off"
    assert "cannot be used" in str(excinfo.value)


def test_an_incompatible_langsmith_without_the_helpers_refuses(monkeypatch):
    import types

    monkeypatch.setitem(
        sys.modules, "langsmith.utils", types.ModuleType("langsmith.utils")
    )
    with pytest.raises(ChatTracingEnabledError):
        assert_tracing_disabled()
    with pytest.raises(ChatTracingEnabledError):
        tracing_enabled_variables({"LANGSMITH_TRACING": "true"})


def test_a_broken_langsmith_refuses_readiness_even_with_valid_settings(
    broken_langsmith, chat_env
):
    with pytest.raises(ChatTracingEnabledError):
        get_ready_chat_settings()


def test_is_truish_raising_refuses_live_chat(monkeypatch):
    import langsmith.utils as ls_utils

    def broken(value):
        raise RuntimeError("boom " + SECRET)

    monkeypatch.setattr(ls_utils, "is_truish", broken)
    with pytest.raises(ChatTracingEnabledError) as excinfo:
        tracing_enabled_variables({"LANGSMITH_TRACING": "true"})
    assert SECRET not in str(excinfo.value)
    assert "boom" not in str(excinfo.value)
    with pytest.raises(ChatTracingEnabledError):
        assert_tracing_disabled(
            {"LANGCHAIN_TRACING_V2": "false"}
        )  # a set value reaches is_truish


def test_is_truish_is_not_called_for_variables_that_are_unset_or_blank(monkeypatch):
    import langsmith.utils as ls_utils

    monkeypatch.setattr(ls_utils, "is_truish", lambda value: pytest.fail("called"))
    assert tracing_enabled_variables({}) == ()
    assert tracing_enabled_variables({"LANGSMITH_TRACING": "  "}) == ()


def test_tracing_is_enabled_raising_refuses_live_chat_in_every_environment(monkeypatch):
    import langsmith.utils as ls_utils

    def broken():
        raise RuntimeError("boom " + SECRET)

    monkeypatch.setattr(ls_utils, "tracing_is_enabled", broken)
    with pytest.raises(ChatTracingEnabledError) as excinfo:
        get_ready_chat_settings()
    assert SECRET not in str(excinfo.value)


# ---------------------------------------------------- absent is decided without importing


def test_langsmith_is_installed_in_this_environment():
    assert chat_readiness._langsmith_installed() is True


def test_only_a_missing_package_counts_as_absent(monkeypatch):
    monkeypatch.setattr(importlib.util, "find_spec", lambda name, *a, **k: None)
    assert chat_readiness._langsmith_installed() is False


def test_a_find_spec_that_cannot_tell_counts_as_installed(monkeypatch):
    def cannot_tell(name, *args, **kwargs):
        raise ValueError("langsmith.__spec__ is None")

    monkeypatch.setattr(importlib.util, "find_spec", cannot_tell)
    assert chat_readiness._langsmith_installed() is True
