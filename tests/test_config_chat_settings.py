"""Chat settings through the central Settings (app/core/config.py) and the .env file.

No database and no network. Every test builds its own tiny .env under tmp_path and points the
Settings class at it, so a developer's real .env is never read, and the process environment the
test needs is set (and restored) by monkeypatch.
"""

import pytest
from pydantic import SecretStr, ValidationError

from app.core import chat_config
from app.core.chat_config import (
    DEFAULT_MODEL,
    MAX_DAILY_TOKEN_LIMIT,
    MAX_REQUEST_RESERVATION,
    ChatConfigError,
    ChatSettings,
    load_chat_settings,
)
from app.core.chat_readiness import (
    TRACING_ENV_VARS,
    ChatTracingEnabledError,
    get_ready_chat_settings,
    reset_chat_settings_cache,
)
from app.core.config import Settings, load_settings

KEY = "gsk_test_key_value_0123456789"
SECRET_KEY_VALUE = "k" * 40
DATABASE_URL = "postgresql://u:p@localhost:1/x_test"

# Every environment variable Settings reads, so a test controls all of them.
SETTINGS_ENV_NAMES = (
    "APP_NAME",
    "ENVIRONMENT",
    "DATABASE_URL",
    "SECRET_KEY",
    "ALGORITHM",
    "ACCESS_TOKEN_EXPIRE_MINUTES",
    "UPLOAD_DIR",
    "MAX_UPLOAD_MB",
    "ALLOWED_EXTENSIONS",
    "EMBEDDING_MODEL_ID",
    "EMBEDDING_MODEL_REVISION",
    "EMBEDDING_BATCH_SIZE",
    "INDEXING_LEASE_MINUTES",
    "GROQ_API_KEY",
    "CHAT_DAILY_TOKEN_LIMIT",
    "CHAT_MODEL",
    "CHAT_CONTEXTUALIZATION_ENABLED",
)


@pytest.fixture
def env(monkeypatch, tmp_path):
    """A blank process environment for Settings, plus a helper that writes the .env file."""
    for name in (*SETTINGS_ENV_NAMES, *TRACING_ENV_VARS):
        monkeypatch.delenv(name, raising=False)
    dotenv_path = tmp_path / ".env"
    monkeypatch.setitem(Settings.model_config, "env_file", str(dotenv_path))
    reset_chat_settings_cache()

    class Env:
        path = dotenv_path

        @staticmethod
        def write(**values):
            lines = [f"{name}={value}" for name, value in values.items()]
            dotenv_path.write_text("\n".join(lines) + "\n", encoding="utf-8")

        @staticmethod
        def write_valid_app(**extra):
            Env.write(DATABASE_URL=DATABASE_URL, SECRET_KEY=SECRET_KEY_VALUE, **extra)

        @staticmethod
        def set(name, value):
            monkeypatch.setenv(name, value)

    yield Env
    reset_chat_settings_cache()


@pytest.fixture
def langsmith_state():
    from langsmith import utils

    utils.get_env_var.cache_clear()
    yield utils
    utils.get_env_var.cache_clear()


# ------------------------------------------------------------------ central configuration


class TestSettingsFromDotenv:
    def test_application_settings_load_from_dotenv(self, env):
        env.write(
            APP_NAME="Custom API",
            ENVIRONMENT="staging",
            DATABASE_URL=DATABASE_URL,
            SECRET_KEY=SECRET_KEY_VALUE,
            ALGORITHM="HS512",
            ACCESS_TOKEN_EXPIRE_MINUTES="30",
            UPLOAD_DIR="somewhere",
            MAX_UPLOAD_MB="7",
            EMBEDDING_BATCH_SIZE="2",
            INDEXING_LEASE_MINUTES="20",
        )
        s = load_settings()
        assert s.app_name == "Custom API"
        assert s.environment == "staging"
        assert s.database_url == DATABASE_URL
        assert s.secret_key == SECRET_KEY_VALUE
        assert s.algorithm == "HS512"
        assert s.access_token_expire_minutes == 30
        assert s.upload_dir == "somewhere"
        assert s.max_upload_mb == 7
        assert s.embedding_batch_size == 2
        assert s.indexing_lease_minutes == 20

    def test_existing_defaults_are_unchanged(self, env):
        env.write_valid_app()
        s = load_settings()
        assert s.app_name == "DocuMind API"
        assert s.environment == "development"
        assert s.algorithm == "HS256"
        assert s.access_token_expire_minutes == 60
        assert s.upload_dir == "uploads"
        assert s.max_upload_mb == 10
        assert s.allowed_extensions == [".pdf", ".txt", ".md", ".docx"]
        assert s.embedding_model_id == "intfloat/multilingual-e5-small"
        assert s.embedding_batch_size == 1
        assert s.indexing_lease_minutes == 15

    def test_missing_chat_credentials_do_not_prevent_initialisation(self, env):
        env.write_valid_app()
        s = load_settings()
        assert s.groq_api_key is None
        assert s.chat_daily_token_limit is None
        assert s.chat_model == DEFAULT_MODEL == "openai/gpt-oss-20b"

    def test_the_groq_key_is_a_secretstr_and_never_shown(self, env):
        env.write_valid_app(GROQ_API_KEY=KEY)
        s = load_settings()
        assert isinstance(s.groq_api_key, SecretStr)
        assert s.groq_api_key.get_secret_value() == KEY
        assert KEY not in repr(s)
        assert KEY not in str(s)
        assert KEY not in repr(s.model_dump())

    def test_uppercase_dotenv_keys_map_to_the_chat_fields(self, env):
        env.write_valid_app(
            GROQ_API_KEY=KEY, CHAT_DAILY_TOKEN_LIMIT="250000", CHAT_MODEL="openai/gpt-oss-120b"
        )
        s = load_settings()
        assert s.groq_api_key.get_secret_value() == KEY
        assert s.chat_daily_token_limit == "250000"
        assert s.chat_model == "openai/gpt-oss-120b"

    def test_the_process_environment_overrides_dotenv(self, env):
        env.write_valid_app(CHAT_DAILY_TOKEN_LIMIT="250000", CHAT_MODEL="from-dotenv")
        env.set("CHAT_DAILY_TOKEN_LIMIT", "300000")
        env.set("GROQ_API_KEY", KEY)
        s = load_settings()
        assert s.chat_daily_token_limit == "300000"
        assert s.groq_api_key.get_secret_value() == KEY
        assert s.chat_model == "from-dotenv"

    def test_empty_values_as_in_env_example_still_start_the_application(self, env):
        env.write_valid_app(GROQ_API_KEY="", CHAT_DAILY_TOKEN_LIMIT="", CHAT_MODEL=DEFAULT_MODEL)
        s = load_settings()
        assert s.groq_api_key.get_secret_value() == ""
        assert s.chat_daily_token_limit == ""

    @pytest.mark.parametrize(
        "line",
        [
            "LANGSMITH_TRACING=true",
            "LANGCHAIN_TRACING_V2=true",
            "OBSERVABILITY_JSONL_PATH=/tmp/x.jsonl",
            "GROQ_API_KEYS=typo",
            "CHAT_MODELS=typo",
            "SOMETHING_ELSE=1",
        ],
    )
    def test_unknown_dotenv_keys_are_still_rejected(self, env, line):
        env.write_valid_app()
        with env.path.open("a", encoding="utf-8") as handle:
            handle.write(line + "\n")
        with pytest.raises(ValidationError) as info:
            load_settings()
        assert {e["type"] for e in info.value.errors()} == {"extra_forbidden"}

    def test_existing_validation_is_intact(self, env):
        env.write_valid_app()
        base = {"_env_file": None, "database_url": DATABASE_URL, "secret_key": SECRET_KEY_VALUE}
        assert Settings(**base).secret_key == SECRET_KEY_VALUE
        for bad in (
            {"secret_key": "too-short"},
            {"database_url": None},
            {"embedding_model_revision": "not-a-commit-hash"},
            {"embedding_model_id": " padded "},
            {"embedding_batch_size": 0},
            {"indexing_lease_minutes": 0},
        ):
            kwargs = {**base, **bad}
            if kwargs["database_url"] is None:
                del kwargs["database_url"]  # "missing", not "None": keep _env_file=None
            with pytest.raises(ValidationError):
                Settings(**kwargs)

    @pytest.mark.parametrize("name", ["DATABASE_URL", "SECRET_KEY"])
    def test_required_application_settings_are_still_required(self, env, name):
        values = {"DATABASE_URL": DATABASE_URL, "SECRET_KEY": SECRET_KEY_VALUE}
        del values[name]
        env.write(**values)
        with pytest.raises(ValidationError):
            load_settings()

    @pytest.mark.parametrize(
        "raw", ["010", " 100000", "100000 ", "+100000", "-5", "1.0", "1e5", "True", "１" * 6]
    )
    def test_the_daily_limit_is_kept_verbatim_never_coerced_to_an_integer(
        self, env, monkeypatch, raw
    ):
        env.write_valid_app()
        monkeypatch.setenv("CHAT_DAILY_TOKEN_LIMIT", raw)
        assert load_settings().chat_daily_token_limit == raw

    def test_a_non_string_daily_limit_is_rejected_not_coerced(self, env):
        env.write_valid_app()
        for bad in (100000, 100000.0, True):
            with pytest.raises(ValidationError):
                Settings(
                    _env_file=None,
                    database_url=DATABASE_URL,
                    secret_key=SECRET_KEY_VALUE,
                    chat_daily_token_limit=bad,
                )


# --------------------------------------------------------- chat validation, central source


def valid_chat(env, **overrides):
    values = {
        "GROQ_API_KEY": KEY,
        "CHAT_DAILY_TOKEN_LIMIT": "100000",
        **overrides,
    }
    env.write_valid_app(**{k: v for k, v in values.items() if v is not None})


class TestChatValidationThroughCentralSettings:
    def test_valid_dotenv_settings_are_accepted(self, env):
        valid_chat(env)
        s = load_chat_settings()
        assert isinstance(s, ChatSettings)
        assert s.groq_api_key.get_secret_value() == KEY
        assert s.daily_token_limit == 100000
        assert s.model == DEFAULT_MODEL

    def test_valid_process_environment_settings_are_accepted(self, env):
        env.write_valid_app()
        env.set("GROQ_API_KEY", KEY)
        env.set("CHAT_DAILY_TOKEN_LIMIT", "250000")
        env.set("CHAT_MODEL", "openai/gpt-oss-120b")
        s = load_chat_settings()
        assert (s.daily_token_limit, s.model) == (250000, "openai/gpt-oss-120b")

    def test_missing_api_key_is_rejected(self, env):
        valid_chat(env, GROQ_API_KEY=None)
        with pytest.raises(ChatConfigError, match="GROQ_API_KEY is required"):
            load_chat_settings()

    def test_missing_daily_limit_is_rejected(self, env):
        valid_chat(env, CHAT_DAILY_TOKEN_LIMIT=None)
        with pytest.raises(ChatConfigError, match="CHAT_DAILY_TOKEN_LIMIT is required"):
            load_chat_settings()

    def test_both_missing_names_both_variables(self, env):
        env.write_valid_app()
        with pytest.raises(ChatConfigError) as info:
            load_chat_settings()
        assert "GROQ_API_KEY" in str(info.value)
        assert "CHAT_DAILY_TOKEN_LIMIT" in str(info.value)

    def test_empty_values_as_copied_from_env_example_are_rejected_for_chat(self, env):
        valid_chat(env, GROQ_API_KEY="", CHAT_DAILY_TOKEN_LIMIT="")
        with pytest.raises(ChatConfigError) as info:
            load_chat_settings()
        assert str(info.value).count("must not be empty") == 2

    @pytest.mark.parametrize(
        "raw",
        [
            "0",
            "-100000",
            "+100000",
            "0100000",
            "000",
            "100000.0",
            "100,000",
            "100_000",
            "1e5",
            str(MAX_DAILY_TOKEN_LIMIT + 1),
            str(MAX_REQUEST_RESERVATION - 1),
            "٥٠٠٠٠",
        ],
    )
    def test_invalid_daily_limits_are_rejected(self, env, raw):
        valid_chat(env, CHAT_DAILY_TOKEN_LIMIT=raw)
        with pytest.raises(ChatConfigError, match="CHAT_DAILY_TOKEN_LIMIT"):
            load_chat_settings()

    @pytest.mark.parametrize("raw", [" 100000", "100000 ", "100000\n", "1 000"])
    def test_whitespace_in_the_daily_limit_is_rejected(self, env, monkeypatch, raw):
        # Through the process environment: a .env parser strips unquoted outer spaces itself.
        valid_chat(env, CHAT_DAILY_TOKEN_LIMIT=None)
        monkeypatch.setenv("CHAT_DAILY_TOKEN_LIMIT", raw)
        with pytest.raises(ChatConfigError, match="CHAT_DAILY_TOKEN_LIMIT"):
            load_chat_settings()

    def test_the_boundary_values_are_accepted(self, env):
        for raw in (str(MAX_REQUEST_RESERVATION), str(MAX_DAILY_TOKEN_LIMIT)):
            valid_chat(env, CHAT_DAILY_TOKEN_LIMIT=raw)
            assert load_chat_settings().daily_token_limit == int(raw)

    @pytest.mark.parametrize("raw", [KEY + " ", " " + KEY, "gsk with space", KEY + "\n"])
    def test_api_keys_with_whitespace_are_rejected(self, env, monkeypatch, raw):
        valid_chat(env, GROQ_API_KEY=None)
        monkeypatch.setenv("GROQ_API_KEY", raw)
        with pytest.raises(ChatConfigError, match="whitespace"):
            load_chat_settings()

    def test_a_missing_model_uses_the_default(self, env):
        valid_chat(env)
        assert load_chat_settings().model == "openai/gpt-oss-20b"

    @pytest.mark.parametrize("raw", ["a b", "-x", "/x", "x" * 101, "bad model!"])
    def test_invalid_model_names_are_rejected_not_defaulted(self, env, raw):
        valid_chat(env, CHAT_MODEL=f'"{raw}"')
        with pytest.raises(ChatConfigError, match="CHAT_MODEL"):
            load_chat_settings()

    def test_an_empty_model_is_rejected_not_defaulted(self, env):
        valid_chat(env, CHAT_MODEL="")
        with pytest.raises(ChatConfigError, match="CHAT_MODEL"):
            load_chat_settings()

    def test_secrets_and_bad_values_never_appear_in_messages_or_representations(self, env):
        valid_chat(
            env,
            GROQ_API_KEY='"sk-secret value"',
            CHAT_DAILY_TOKEN_LIMIT='"12 3456"',
            CHAT_MODEL='"bad model"',
        )
        with pytest.raises(ChatConfigError) as info:
            load_chat_settings()
        shown = str(info.value) + repr(info.value)
        for leaked in ("sk-secret", "12 3456", "bad model"):
            assert leaked not in shown

    def test_the_valid_result_masks_the_key(self, env):
        valid_chat(env)
        s = load_chat_settings()
        assert KEY not in repr(s) and KEY not in str(s)

    def test_an_unrelated_invalid_setting_is_reported_by_name_without_its_value(self, env):
        leak = "short-secret-do-not-show"
        env.write(DATABASE_URL=DATABASE_URL, SECRET_KEY=leak, GROQ_API_KEY=KEY)
        with pytest.raises(ChatConfigError) as info:
            load_chat_settings()
        assert "SECRET_KEY" in str(info.value)
        for hidden in (leak, KEY):
            assert hidden not in str(info.value) + repr(info.value)
        assert info.value.__cause__ is None and info.value.__suppress_context__

    def test_an_unknown_dotenv_key_is_reported_by_name_without_its_value(self, env):
        valid_chat(env, SURPRISE_KEY="surprise-value")
        with pytest.raises(ChatConfigError) as info:
            load_chat_settings()
        assert "SURPRISE_KEY" in str(info.value)
        assert "surprise-value" not in str(info.value)

    def test_an_explicit_mapping_still_bypasses_settings_and_dotenv(self, env):
        valid_chat(env)  # a valid .env that must be ignored
        with pytest.raises(ChatConfigError):
            load_chat_settings({})


# ------------------------------------------------------------- contextualization flag (R5.3.4)

FLAG = "CHAT_CONTEXTUALIZATION_ENABLED"


def approve_activation(monkeypatch):
    """Test-only: stand in for the reviewed code change that would approve activation."""
    monkeypatch.setattr(chat_config, "CONTEXTUALIZATION_ACTIVATION_APPROVED", True)


class TestContextualizationFlagThroughCentralSettings:
    def test_the_setting_is_optional_and_unset_by_default(self, env):
        env.write_valid_app()
        assert load_settings().chat_contextualization_enabled is None

    @pytest.mark.parametrize("raw", ["", "false", "true", "True", "1", "garbage"])
    def test_any_value_is_kept_verbatim_and_never_stops_the_application(self, env, raw):
        env.write_valid_app(**{FLAG: raw})
        assert load_settings().chat_contextualization_enabled == raw

    def test_unset_is_disabled(self, env):
        valid_chat(env)
        assert load_chat_settings().contextualization_enabled is False

    @pytest.mark.parametrize("source", ["dotenv", "process"])
    def test_false_is_disabled(self, env, source):
        valid_chat(env, **({FLAG: "false"} if source == "dotenv" else {}))
        if source == "process":
            env.set(FLAG, "false")
        assert load_chat_settings().contextualization_enabled is False

    @pytest.mark.parametrize("source", ["dotenv", "process"])
    def test_true_is_refused_while_activation_is_not_approved(self, env, source):
        valid_chat(env, **({FLAG: "true"} if source == "dotenv" else {}))
        if source == "process":
            env.set(FLAG, "true")
        with pytest.raises(ChatConfigError, match="not approved") as info:
            load_chat_settings()
        assert FLAG in str(info.value)

    @pytest.mark.parametrize("source", ["dotenv", "process"])
    def test_true_is_enabled_once_approved(self, env, monkeypatch, source):
        approve_activation(monkeypatch)
        valid_chat(env, **({FLAG: "true"} if source == "dotenv" else {}))
        if source == "process":
            env.set(FLAG, "true")
        assert load_chat_settings().contextualization_enabled is True

    @pytest.mark.parametrize("source", ["dotenv", "process"])
    @pytest.mark.parametrize("raw", ["", "True", "FALSE", "1", "yes"])
    def test_empty_and_invalid_values_are_rejected(self, env, source, raw):
        valid_chat(env, **({FLAG: raw} if source == "dotenv" else {}))
        if source == "process":
            env.set(FLAG, raw)
        with pytest.raises(ChatConfigError, match=FLAG):
            load_chat_settings()

    def test_the_process_environment_wins_over_dotenv(self, env):
        valid_chat(env, **{FLAG: "true"})
        env.set(FLAG, "false")
        assert load_chat_settings().contextualization_enabled is False
        valid_chat(env, **{FLAG: "false"})
        env.set(FLAG, "true")
        with pytest.raises(ChatConfigError, match="not approved"):
            load_chat_settings()

    def test_an_explicit_mapping_ignores_the_central_flag(self, env):
        valid_chat(env, **{FLAG: "true"})
        mapping = {"GROQ_API_KEY": KEY, "CHAT_DAILY_TOKEN_LIMIT": "100000"}
        assert load_chat_settings(mapping).contextualization_enabled is False

    def test_readiness_refuses_true_and_does_not_cache_the_refusal(
        self, env, langsmith_state
    ):
        valid_chat(env, **{FLAG: "true"})
        with pytest.raises(ChatConfigError, match="not approved"):
            get_ready_chat_settings()
        valid_chat(env, **{FLAG: "false"})
        assert get_ready_chat_settings().contextualization_enabled is False


# ------------------------------------------------------------------------------- readiness


class TestReadinessThroughCentralSettings:
    def test_startup_settings_need_no_chat_credentials(self, env):
        env.write_valid_app()
        load_settings()  # what application startup does; no chat variable involved
        with pytest.raises(ChatConfigError):
            get_ready_chat_settings()  # only live chat is refused

    def test_valid_dotenv_settings_make_chat_ready(self, env, langsmith_state):
        valid_chat(env)
        assert get_ready_chat_settings().daily_token_limit == 100000

    def test_a_success_is_cached_and_the_source_is_not_read_again(self, env, langsmith_state):
        valid_chat(env)
        first = get_ready_chat_settings()
        valid_chat(env, GROQ_API_KEY=None)  # now invalid on disk
        assert get_ready_chat_settings() is first

    def test_a_failure_is_not_cached(self, env, langsmith_state):
        env.write_valid_app()
        with pytest.raises(ChatConfigError):
            get_ready_chat_settings()
        valid_chat(env)
        assert get_ready_chat_settings().daily_token_limit == 100000

    def test_the_cache_can_be_reset(self, env, langsmith_state):
        valid_chat(env)
        first = get_ready_chat_settings()
        valid_chat(env, CHAT_DAILY_TOKEN_LIMIT="250000")
        assert get_ready_chat_settings() is first
        reset_chat_settings_cache()
        assert get_ready_chat_settings().daily_token_limit == 250000

    def test_tracing_is_checked_on_every_call_even_when_settings_are_cached(
        self, env, monkeypatch, langsmith_state
    ):
        valid_chat(env)
        first = get_ready_chat_settings()
        monkeypatch.setenv("LANGSMITH_TRACING", "true")
        langsmith_state.get_env_var.cache_clear()
        with pytest.raises(ChatTracingEnabledError):
            get_ready_chat_settings()
        monkeypatch.delenv("LANGSMITH_TRACING")
        langsmith_state.get_env_var.cache_clear()
        assert get_ready_chat_settings() is first

    @pytest.mark.parametrize("name", TRACING_ENV_VARS)
    def test_every_tracing_variable_refuses_even_with_valid_settings(
        self, env, monkeypatch, langsmith_state, name
    ):
        valid_chat(env)
        monkeypatch.setenv(name, "true")
        langsmith_state.get_env_var.cache_clear()
        with pytest.raises(ChatTracingEnabledError, match=name):
            get_ready_chat_settings()

    def test_tracing_wins_over_a_missing_chat_setting(self, env, monkeypatch, langsmith_state):
        env.write_valid_app()
        monkeypatch.setenv("LANGCHAIN_TRACING_V2", "true")
        langsmith_state.get_env_var.cache_clear()
        with pytest.raises(ChatTracingEnabledError):
            get_ready_chat_settings()

    def test_a_tracing_variable_in_dotenv_is_not_a_way_to_configure_tracing(self, env):
        valid_chat(env, LANGSMITH_TRACING="false")
        with pytest.raises(ChatConfigError, match="LANGSMITH_TRACING"):
            get_ready_chat_settings()

    def test_a_broken_langsmith_still_fails_closed_with_valid_settings(
        self, env, monkeypatch
    ):
        import sys

        valid_chat(env)
        monkeypatch.setitem(sys.modules, "langsmith.utils", None)
        with pytest.raises(ChatTracingEnabledError):
            get_ready_chat_settings()

    def test_the_secret_never_appears_in_a_readiness_error(self, env, monkeypatch, langsmith_state):
        valid_chat(env)
        monkeypatch.setenv("LANGSMITH_TRACING", "true")
        langsmith_state.get_env_var.cache_clear()
        with pytest.raises(ChatTracingEnabledError) as info:
            get_ready_chat_settings()
        assert KEY not in str(info.value) + repr(info.value)
