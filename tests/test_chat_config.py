"""Tests for app/core/chat_config.py (C9.1): pure, no database, no network."""

import dataclasses
import importlib
import importlib.metadata
import json
import os
import pathlib
import subprocess
import sys

import pytest
from pydantic import SecretStr

from app.core import chat_config
from app.core.chat_config import (
    ANSWER_TAGS_PROMPT_TOKEN_BUDGET,
    DEFAULT_MODEL,
    ENV_ANSWER_TAGS_ENABLED,
    ENV_CONTEXTUALIZATION_ENABLED,
    ENV_DAILY_TOKEN_LIMIT,
    ENV_GROQ_API_KEY,
    ENV_MODEL,
    LEASE_MARGIN_SECONDS,
    LEASE_SECONDS,
    MAX_COMPLETION_TOKENS,
    MAX_DAILY_TOKEN_LIMIT,
    MAX_REQUEST_RESERVATION,
    MAX_TAGGED_REQUEST_RESERVATION,
    PER_REQUEST_TOKEN_CEILING,
    PROMPT_TOKEN_BUDGET,
    PROVIDER_TIMEOUT_SECONDS,
    RETRY_AFTER_MAX_SECONDS,
    TOP_K,
    ChatConfigError,
    ChatSettings,
    load_chat_settings,
)

PROJECT_ROOT = pathlib.Path(__file__).resolve().parent.parent
KEY = "gsk_test_key_value_0123456789"


def good_env(**overrides):
    env = {ENV_DAILY_TOKEN_LIMIT: "100000", ENV_GROQ_API_KEY: KEY}
    env.update(overrides)
    return {k: v for k, v in env.items() if v is not None}


class TestValidLoad:
    def test_loads_required_values_with_default_model(self):
        s = load_chat_settings(good_env())
        assert isinstance(s, ChatSettings)
        assert s.daily_token_limit == 100000
        assert s.model == DEFAULT_MODEL == "openai/gpt-oss-20b"
        assert s.groq_api_key.get_secret_value() == KEY

    def test_model_override(self):
        assert load_chat_settings(
            good_env(**{ENV_MODEL: "openai/gpt-oss-120b"})
        ).model == ("openai/gpt-oss-120b")

    def test_does_not_mutate_the_mapping(self):
        env = good_env()
        before = dict(env)
        load_chat_settings(env)
        assert env == before

    def test_default_source_is_the_process_environment_read_at_call_time(
        self, monkeypatch
    ):
        monkeypatch.delenv(ENV_DAILY_TOKEN_LIMIT, raising=False)
        monkeypatch.delenv(ENV_GROQ_API_KEY, raising=False)
        monkeypatch.delenv(ENV_CONTEXTUALIZATION_ENABLED, raising=False)
        with pytest.raises(ChatConfigError):
            load_chat_settings()
        monkeypatch.setenv(ENV_DAILY_TOKEN_LIMIT, "250000")
        monkeypatch.setenv(ENV_GROQ_API_KEY, KEY)
        assert load_chat_settings().daily_token_limit == 250000

    def test_settings_are_frozen_and_slotted(self):
        s = load_chat_settings(good_env())
        with pytest.raises(dataclasses.FrozenInstanceError):
            s.daily_token_limit = 1  # type: ignore[misc]
        assert not hasattr(s, "__dict__")


class TestDailyLimit:
    def test_missing_is_an_error_not_a_default(self):
        with pytest.raises(ChatConfigError, match=ENV_DAILY_TOKEN_LIMIT):
            load_chat_settings(good_env(**{ENV_DAILY_TOKEN_LIMIT: None}))

    @pytest.mark.parametrize(
        "raw",
        [
            "",
            " 100000",
            "100000 ",
            "100000\n",
            "100_000",
            "100,000",
            "100000.0",
            "1e5",
            "0x186a0",
            "+100000",
            "-100000",
            "0",
            "000",
            "0100000",
            "True",
            "none",
            "\u0665\u0660\u0660\u0660\u0660",  # Arabic-Indic digits: str.isdigit() accepts them
            "\uff11\uff10\uff10\uff10\uff10\uff10",  # full-width digits
        ],
    )
    def test_rejects_anything_but_plain_ascii_positive_integers(self, raw):
        with pytest.raises(ChatConfigError, match=ENV_DAILY_TOKEN_LIMIT):
            load_chat_settings(good_env(**{ENV_DAILY_TOKEN_LIMIT: raw}))

    def test_non_string_value_is_rejected(self):
        with pytest.raises(ChatConfigError, match=ENV_DAILY_TOKEN_LIMIT):
            load_chat_settings(good_env(**{ENV_DAILY_TOKEN_LIMIT: 100000}))

    def test_lower_bound_is_the_largest_single_reservation(self):
        assert (
            load_chat_settings(
                good_env(**{ENV_DAILY_TOKEN_LIMIT: str(MAX_REQUEST_RESERVATION)})
            ).daily_token_limit
            == MAX_REQUEST_RESERVATION
        )
        with pytest.raises(ChatConfigError, match="at least"):
            load_chat_settings(
                good_env(**{ENV_DAILY_TOKEN_LIMIT: str(MAX_REQUEST_RESERVATION - 1)})
            )

    def test_upper_bound_is_int4(self):
        assert MAX_DAILY_TOKEN_LIMIT == 2**31 - 1
        assert (
            load_chat_settings(
                good_env(**{ENV_DAILY_TOKEN_LIMIT: str(MAX_DAILY_TOKEN_LIMIT)})
            ).daily_token_limit
            == MAX_DAILY_TOKEN_LIMIT
        )
        with pytest.raises(ChatConfigError, match="at most"):
            load_chat_settings(
                good_env(**{ENV_DAILY_TOKEN_LIMIT: str(MAX_DAILY_TOKEN_LIMIT + 1)})
            )

    def test_huge_digit_string_is_rejected_without_error_noise(self):
        with pytest.raises(ChatConfigError, match="at most"):
            load_chat_settings(good_env(**{ENV_DAILY_TOKEN_LIMIT: "9" * 400}))


class TestApiKey:
    def test_missing(self):
        with pytest.raises(ChatConfigError, match=ENV_GROQ_API_KEY):
            load_chat_settings(good_env(**{ENV_GROQ_API_KEY: None}))

    def test_empty(self):
        with pytest.raises(ChatConfigError, match="must not be empty"):
            load_chat_settings(good_env(**{ENV_GROQ_API_KEY: ""}))

    @pytest.mark.parametrize(
        "raw", [KEY + "\n", " " + KEY, KEY + " ", "gsk with space", "gsk\ttab"]
    )
    def test_whitespace_is_rejected(self, raw):
        with pytest.raises(ChatConfigError, match="whitespace"):
            load_chat_settings(good_env(**{ENV_GROQ_API_KEY: raw}))

    def test_non_string_value_is_rejected(self):
        with pytest.raises(ChatConfigError, match=ENV_GROQ_API_KEY):
            load_chat_settings(good_env(**{ENV_GROQ_API_KEY: 12345}))

    def test_secret_is_masked_in_repr_and_str(self):
        s = load_chat_settings(good_env())
        assert KEY not in repr(s)
        assert KEY not in str(s)
        assert KEY not in repr(s.groq_api_key)


class TestModel:
    @pytest.mark.parametrize(
        "raw",
        [
            "openai/gpt-oss-20b",
            "openai/gpt-oss-120b",
            "llama-3.3-70b-versatile",
            "a",
            "m:1.5_b",
        ],
    )
    def test_accepts_plausible_ids(self, raw):
        assert load_chat_settings(good_env(**{ENV_MODEL: raw})).model == raw

    @pytest.mark.parametrize(
        "raw",
        [
            "",
            " ",
            " openai/x",
            "openai/x ",
            "a b",
            "x" * 101,
            "/x",
            "-x",
            "x\n",
            "モデル",
        ],
    )
    def test_rejects_malformed_ids_instead_of_falling_back_to_the_default(self, raw):
        with pytest.raises(ChatConfigError, match=ENV_MODEL):
            load_chat_settings(good_env(**{ENV_MODEL: raw}))

    def test_non_string_value_is_rejected(self):
        with pytest.raises(ChatConfigError, match=ENV_MODEL):
            load_chat_settings(good_env(**{ENV_MODEL: 7}))


class TestErrorReporting:
    def test_every_problem_is_reported_in_one_error(self):
        with pytest.raises(ChatConfigError) as info:
            load_chat_settings({ENV_MODEL: "bad model"})
        message = str(info.value)
        assert ENV_DAILY_TOKEN_LIMIT in message
        assert ENV_GROQ_API_KEY in message
        assert ENV_MODEL in message

    def test_messages_never_contain_secret_or_bad_values(self):
        env = good_env(
            **{
                ENV_DAILY_TOKEN_LIMIT: "12 3456",
                ENV_GROQ_API_KEY: "sk-secret value",
                ENV_MODEL: "bad model",
            }
        )
        with pytest.raises(ChatConfigError) as info:
            load_chat_settings(env)
        message = str(info.value)
        for leaked in ("12 3456", "sk-secret", "bad model"):
            assert leaked not in message

    def test_an_explicit_mapping_is_the_only_source_dotenv_is_not_consulted(
        self, tmp_path, monkeypatch
    ):
        # The pure form: with a mapping, neither the environment nor .env is read. (Without a
        # mapping the central Settings, and so .env, is the source: test_config_chat_settings.py.)
        (tmp_path / ".env").write_text(
            f"{ENV_DAILY_TOKEN_LIMIT}=100000\n{ENV_GROQ_API_KEY}={KEY}\n",
            encoding="utf-8",
        )
        monkeypatch.chdir(tmp_path)
        with pytest.raises(ChatConfigError):
            load_chat_settings({})


INVALID_FLAG_VALUES = [
    "",
    "True",
    "TRUE",
    "tRue",
    "False",
    "FALSE",
    " true",
    "true ",
    "true\n",
    " false",
    "1",
    "0",
    "yes",
    "no",
    "on",
    "off",
    "enabled",
    "\uff54rue",  # fullwidth "t"
]


def approve_activation(monkeypatch):
    """Test-only: stand in for the reviewed code change that would approve activation."""
    monkeypatch.setattr(chat_config, "CONTEXTUALIZATION_ACTIVATION_APPROVED", True)


def flag_env(value):
    return good_env(**{ENV_CONTEXTUALIZATION_ENABLED: value})


class TestContextualizationFlag:
    def test_the_variable_name(self):
        assert ENV_CONTEXTUALIZATION_ENABLED == "CHAT_CONTEXTUALIZATION_ENABLED"

    def test_activation_is_not_approved_in_this_build(self):
        assert chat_config.CONTEXTUALIZATION_ACTIVATION_APPROVED is False

    def test_unset_is_disabled(self):
        assert load_chat_settings(good_env()).contextualization_enabled is False

    def test_explicit_false_is_disabled(self):
        s = load_chat_settings(flag_env("false"))
        assert s.contextualization_enabled is False

    def test_true_is_refused_while_activation_is_not_approved(self):
        with pytest.raises(ChatConfigError, match="not approved") as info:
            load_chat_settings(flag_env("true"))
        assert ENV_CONTEXTUALIZATION_ENABLED in str(info.value)

    def test_true_is_enabled_once_activation_is_approved(self, monkeypatch):
        approve_activation(monkeypatch)
        s = load_chat_settings(flag_env("true"))
        assert s.contextualization_enabled is True

    @pytest.mark.parametrize("raw", [None, "false"])
    def test_approval_alone_does_not_enable_it(self, monkeypatch, raw):
        approve_activation(monkeypatch)
        assert load_chat_settings(flag_env(raw)).contextualization_enabled is False

    @pytest.mark.parametrize("approved", [1, "true", "False", None])
    def test_only_the_literal_true_constant_approves(self, monkeypatch, approved):
        monkeypatch.setattr(
            chat_config, "CONTEXTUALIZATION_ACTIVATION_APPROVED", approved
        )
        with pytest.raises(ChatConfigError, match="not approved"):
            load_chat_settings(flag_env("true"))
        with pytest.raises(ChatConfigError, match="not approved"):
            ChatSettings(SecretStr(KEY), 100000, DEFAULT_MODEL, True)

    @pytest.mark.parametrize("approved", [False, True])
    @pytest.mark.parametrize("raw", INVALID_FLAG_VALUES)
    def test_empty_and_other_strings_are_rejected(self, monkeypatch, raw, approved):
        if approved:
            approve_activation(monkeypatch)
        with pytest.raises(ChatConfigError, match='exactly "true" or "false"') as info:
            load_chat_settings(flag_env(raw))
        assert ENV_CONTEXTUALIZATION_ENABLED in str(info.value)

    @pytest.mark.parametrize("raw", [True, False, 0, 1, b"true", ["true"]])
    def test_non_strings_are_rejected(self, monkeypatch, raw):
        approve_activation(monkeypatch)
        with pytest.raises(ChatConfigError, match=ENV_CONTEXTUALIZATION_ENABLED):
            load_chat_settings(flag_env(raw))

    def test_a_rejected_value_is_not_echoed(self):
        with pytest.raises(ChatConfigError) as info:
            load_chat_settings(flag_env("do-not-echo-this-value"))
        assert "do-not-echo-this-value" not in str(info.value) + repr(info.value)

    def test_it_is_reported_together_with_other_problems(self):
        env = good_env(
            **{ENV_DAILY_TOKEN_LIMIT: None, ENV_CONTEXTUALIZATION_ENABLED: "maybe"}
        )
        with pytest.raises(ChatConfigError) as info:
            load_chat_settings(env)
        message = str(info.value)
        assert ENV_DAILY_TOKEN_LIMIT in message
        assert ENV_CONTEXTUALIZATION_ENABLED in message

    def test_unset_and_false_load_identical_settings(self):
        unset = load_chat_settings(good_env())
        false = load_chat_settings(flag_env("false"))
        for field in ("daily_token_limit", "model", "contextualization_enabled"):
            assert getattr(unset, field) == getattr(false, field)
        assert unset.groq_api_key.get_secret_value() == KEY
        assert false.groq_api_key.get_secret_value() == KEY

    def test_other_error_messages_are_unchanged_when_disabled(self):
        messages = []
        for flag in (None, "false"):
            with pytest.raises(ChatConfigError) as info:
                load_chat_settings(
                    good_env(
                        **{ENV_GROQ_API_KEY: None, ENV_CONTEXTUALIZATION_ENABLED: flag}
                    )
                )
            messages.append(str(info.value))
        assert (
            messages
            == [f"invalid chat configuration: {ENV_GROQ_API_KEY} is required"] * 2
        )


class TestContextualizationFlagOnDirectConstruction:
    def test_existing_three_argument_constructors_still_work(self):
        positional = ChatSettings(SecretStr(KEY), 100000, DEFAULT_MODEL)
        keyword = ChatSettings(
            groq_api_key=SecretStr(KEY), daily_token_limit=100000, model=DEFAULT_MODEL
        )
        assert positional.contextualization_enabled is False
        assert keyword.contextualization_enabled is False

    def test_the_flag_fields_are_last_and_the_only_ones_with_defaults(self):
        fields = dataclasses.fields(ChatSettings)
        assert [f.name for f in fields] == [
            "groq_api_key",
            "daily_token_limit",
            "model",
            "contextualization_enabled",
            "answer_tags_enabled",
            "general_answers_enabled",
            "history_enabled",
            "hybrid_answers_enabled",
        ]
        assert [f.default is dataclasses.MISSING for f in fields] == [
            True,
            True,
            True,
            False,
            False,
            False,
            False,
            False,
        ]
        assert [f.default for f in fields[-5:]] == [False] * 5

    def test_enabling_by_hand_is_refused_while_not_approved(self):
        with pytest.raises(ChatConfigError, match=ENV_CONTEXTUALIZATION_ENABLED):
            ChatSettings(SecretStr(KEY), 100000, DEFAULT_MODEL, True)
        with pytest.raises(ChatConfigError, match=ENV_CONTEXTUALIZATION_ENABLED):
            ChatSettings(
                groq_api_key=SecretStr(KEY),
                daily_token_limit=100000,
                model=DEFAULT_MODEL,
                contextualization_enabled=True,
            )

    def test_replace_cannot_enable_it_while_not_approved(self):
        disabled = load_chat_settings(good_env())
        with pytest.raises(ChatConfigError, match="not approved"):
            dataclasses.replace(disabled, contextualization_enabled=True)

    def test_the_field_cannot_be_assigned(self):
        s = load_chat_settings(good_env())
        with pytest.raises(dataclasses.FrozenInstanceError):
            s.contextualization_enabled = True  # type: ignore[misc]

    def test_construction_by_hand_is_allowed_once_approved(self, monkeypatch):
        approve_activation(monkeypatch)
        s = ChatSettings(SecretStr(KEY), 100000, DEFAULT_MODEL, True)
        assert s.contextualization_enabled is True

    @pytest.mark.parametrize("approved", [False, True])
    @pytest.mark.parametrize("value", [None, 0, 1, "", "false", "true"])
    def test_non_bool_values_are_refused(self, monkeypatch, value, approved):
        if approved:
            approve_activation(monkeypatch)
        with pytest.raises(ChatConfigError, match="must be a bool"):
            ChatSettings(SecretStr(KEY), 100000, DEFAULT_MODEL, value)


class TestConstants:
    def test_approved_values(self):
        assert TOP_K == 4
        assert MAX_COMPLETION_TOKENS == 1024
        assert PROMPT_TOKEN_BUDGET == 3500
        assert PROVIDER_TIMEOUT_SECONDS == 30
        assert LEASE_SECONDS == 60
        assert RETRY_AFTER_MAX_SECONDS == 15
        assert (
            MAX_REQUEST_RESERVATION
            == PROMPT_TOKEN_BUDGET + MAX_COMPLETION_TOKENS
            == 4524
        )

    def test_the_tagged_budget_applies_beside_the_untouched_untagged_one(self):
        assert (PROMPT_TOKEN_BUDGET, ANSWER_TAGS_PROMPT_TOKEN_BUDGET) == (3500, 3846)
        assert (
            MAX_TAGGED_REQUEST_RESERVATION
            == ANSWER_TAGS_PROMPT_TOKEN_BUDGET + MAX_COMPLETION_TOKENS
            == 4870
        )
        assert MAX_TAGGED_REQUEST_RESERVATION <= PER_REQUEST_TOKEN_CEILING == 6000
        # why the two features cannot be enabled together
        assert (
            chat_config.MAX_REWRITE_RESERVATION + MAX_TAGGED_REQUEST_RESERVATION
            > PER_REQUEST_TOKEN_CEILING
        )

    def test_lease_outlasts_the_provider_timeout_with_margin(self):
        assert LEASE_SECONDS >= PROVIDER_TIMEOUT_SECONDS + LEASE_MARGIN_SECONDS

    def test_reservation_fits_the_per_request_ceiling(self):
        assert MAX_REQUEST_RESERVATION <= PER_REQUEST_TOKEN_CEILING

    def test_the_rewrite_reservation_matches_the_rewrite_limits(self):
        from app.rag import chat_contextualize

        assert chat_config.MAX_REWRITE_RESERVATION == (
            chat_contextualize.MAX_REWRITE_PROMPT_TOKENS
            + chat_contextualize.MAX_REWRITE_COMPLETION_TOKENS
        )
        assert (
            chat_config.MAX_REWRITE_RESERVATION + MAX_REQUEST_RESERVATION
            <= PER_REQUEST_TOKEN_CEILING
        )

    def test_ceiling_is_documented_as_not_a_tpm_safeguard(self):
        doc = chat_config.__doc__ or ""
        assert "not a safeguard for Groq's tokens-per-minute" in doc
        assert "MVP limitation" in doc

    @pytest.mark.parametrize(
        ("name", "value"),
        [
            ("LEASE_SECONDS", 44),
            ("PROMPT_TOKEN_BUDGET", 5000),
            ("MAX_REQUEST_RESERVATION", PER_REQUEST_TOKEN_CEILING + 1),
            ("MAX_REWRITE_RESERVATION", PER_REQUEST_TOKEN_CEILING),
            ("MAX_TAGGED_REQUEST_RESERVATION", PER_REQUEST_TOKEN_CEILING + 1),
        ],
    )
    def test_invariant_check_fires_when_violated(self, monkeypatch, name, value):
        monkeypatch.setattr(chat_config, name, value)
        if name == "PROMPT_TOKEN_BUDGET":
            monkeypatch.setattr(
                chat_config, "MAX_REQUEST_RESERVATION", value + MAX_COMPLETION_TOKENS
            )
        with pytest.raises(RuntimeError):
            chat_config._check_constants()


class TestAnswerTagsAndContextualization:
    """Both locks are opened here only; the build keeps both closed."""

    @pytest.fixture
    def unlocked(self, monkeypatch):
        monkeypatch.setattr(chat_config, "ANSWER_TAGS_ACTIVATION_APPROVED", True)
        monkeypatch.setattr(chat_config, "CONTEXTUALIZATION_ACTIVATION_APPROVED", True)

    def test_both_together_are_refused_by_the_loader(self, unlocked):
        env = good_env(
            **{ENV_ANSWER_TAGS_ENABLED: "true", ENV_CONTEXTUALIZATION_ENABLED: "true"}
        )
        with pytest.raises(ChatConfigError, match="cannot both be enabled"):
            load_chat_settings(env)

    def test_both_together_are_refused_when_built_directly(self, unlocked):
        with pytest.raises(ChatConfigError, match="cannot both be enabled"):
            ChatSettings(
                SecretStr("k"),
                100000,
                "m",
                contextualization_enabled=True,
                answer_tags_enabled=True,
            )

    @pytest.mark.parametrize(
        "name", [ENV_ANSWER_TAGS_ENABLED, ENV_CONTEXTUALIZATION_ENABLED]
    )
    def test_each_alone_is_accepted(self, unlocked, name):
        load_chat_settings(good_env(**{name: "true"}))

    def test_direct_construction_cannot_bypass_the_tagged_daily_limit(self, unlocked):
        def build(limit):
            return ChatSettings(SecretStr("k"), limit, "m", answer_tags_enabled=True)

        assert build(MAX_TAGGED_REQUEST_RESERVATION).daily_token_limit == 4870
        with pytest.raises(ChatConfigError, match="at least 4870"):
            build(MAX_TAGGED_REQUEST_RESERVATION - 1)
        with pytest.raises(ChatConfigError, match="at least 4870"):
            dataclasses.replace(build(4870), daily_token_limit=4869)

    def test_tags_raise_the_smallest_daily_limit(self, unlocked):
        env = good_env(**{ENV_ANSWER_TAGS_ENABLED: "true"})
        env[ENV_DAILY_TOKEN_LIMIT] = str(MAX_TAGGED_REQUEST_RESERVATION)
        assert load_chat_settings(env).daily_token_limit == 4870
        env[ENV_DAILY_TOKEN_LIMIT] = str(MAX_TAGGED_REQUEST_RESERVATION - 1)
        with pytest.raises(ChatConfigError, match="at least 4870"):
            load_chat_settings(env)
        # without tags the same limit is still accepted
        del env[ENV_ANSWER_TAGS_ENABLED]
        assert load_chat_settings(env).daily_token_limit == 4869


def _run_python(code: str) -> subprocess.CompletedProcess:
    env = {k: v for k, v in os.environ.items() if not k.startswith(("CHAT_", "GROQ_"))}
    return subprocess.run(
        [sys.executable, "-c", code],
        check=False,
        cwd=PROJECT_ROOT,
        env=env,
        capture_output=True,
        text=True,
        timeout=60,
    )


class TestImportIsolation:
    def test_import_needs_no_environment_and_pulls_in_no_app_settings_or_providers(
        self,
    ):
        code = (
            "import json, sys\n"
            "import app.core.chat_config\n"
            "print(json.dumps({m: m in sys.modules for m in "
            "('app.core.config', 'app.core.database', 'groq', 'langgraph')}))\n"
        )
        result = _run_python(code)
        assert result.returncode == 0, result.stderr
        assert json.loads(result.stdout) == {
            "app.core.config": False,
            "app.core.database": False,
            "groq": False,
            "langgraph": False,
        }


class TestDependencies:
    @pytest.mark.parametrize(
        ("package", "version"), [("groq", "1.7.0"), ("langgraph", "1.2.22")]
    )
    def test_pinned_version_is_installed(self, package, version):
        assert importlib.metadata.version(package) == version

    @pytest.mark.parametrize("module", ["groq", "langgraph", "langgraph.graph"])
    def test_importable(self, module):
        importlib.import_module(module)

    def test_requirements_pin_both_exactly(self):
        lines = {
            line.strip()
            for line in (PROJECT_ROOT / "requirements.txt")
            .read_text(encoding="utf-8")
            .splitlines()
        }
        assert "groq==1.7.0" in lines
        assert "langgraph==1.2.22" in lines


# ---------------------------------------------------------------- answer tags flag (CP5)


def tags_env(value):
    return good_env(**{ENV_ANSWER_TAGS_ENABLED: value})


def approve_tags(monkeypatch, approved=True):
    """Test-only: stand in for the reviewed code change that would approve activation."""
    monkeypatch.setattr(chat_config, "ANSWER_TAGS_ACTIVATION_APPROVED", approved)


class TestAnswerTagsActivationLock:
    def test_the_variable_name_and_the_locked_constant(self):
        assert ENV_ANSWER_TAGS_ENABLED == "CHAT_ANSWER_TAGS_ENABLED"
        assert chat_config.ANSWER_TAGS_ACTIVATION_APPROVED is False

    @pytest.mark.parametrize("approved", [False, True])
    @pytest.mark.parametrize("value", [None, "false"])
    def test_unset_and_false_are_disabled_whatever_the_lock_says(
        self, monkeypatch, value, approved
    ):
        approve_tags(monkeypatch, approved)
        assert load_chat_settings(tags_env(value)).answer_tags_enabled is False

    def test_true_is_refused_while_the_lock_is_closed(self):
        with pytest.raises(ChatConfigError) as info:
            load_chat_settings(tags_env("true"))
        assert ENV_ANSWER_TAGS_ENABLED in str(info.value)
        assert "not approved" in str(info.value)

    def test_true_is_enabled_only_with_the_lock_open(self, monkeypatch):
        approve_tags(monkeypatch)
        assert load_chat_settings(tags_env("true")).answer_tags_enabled is True

    @pytest.mark.parametrize("approved", [1, "true", "True", None])
    def test_only_the_literal_true_constant_approves(self, monkeypatch, approved):
        approve_tags(monkeypatch, approved)
        with pytest.raises(ChatConfigError, match="not approved"):
            load_chat_settings(tags_env("true"))

    @pytest.mark.parametrize("approved", [False, True])
    @pytest.mark.parametrize(
        "value", ["", " ", "True", "TRUE", "true ", "1", "0", "yes", "on", True, False]
    )
    def test_any_other_value_is_rejected(self, monkeypatch, value, approved):
        approve_tags(monkeypatch, approved)
        with pytest.raises(ChatConfigError, match=ENV_ANSWER_TAGS_ENABLED):
            load_chat_settings(tags_env(value))

    def test_a_rejected_value_is_not_echoed(self):
        with pytest.raises(ChatConfigError) as info:
            load_chat_settings(tags_env("do-not-echo-this-value"))
        assert "do-not-echo-this-value" not in str(info.value) + repr(info.value)

    def test_building_settings_by_hand_cannot_bypass_the_lock(self):
        with pytest.raises(ChatConfigError, match=ENV_ANSWER_TAGS_ENABLED):
            ChatSettings(
                SecretStr(KEY), 100000, DEFAULT_MODEL, answer_tags_enabled=True
            )
        disabled = load_chat_settings(good_env())
        with pytest.raises(ChatConfigError, match="not approved"):
            dataclasses.replace(disabled, answer_tags_enabled=True)

    def test_a_non_bool_field_is_refused(self, monkeypatch):
        approve_tags(monkeypatch)
        with pytest.raises(ChatConfigError, match="answer_tags_enabled must be a bool"):
            ChatSettings(SecretStr(KEY), 100000, DEFAULT_MODEL, answer_tags_enabled=1)

    def test_the_two_locks_are_independent(self, monkeypatch):
        approve_tags(monkeypatch)
        with pytest.raises(ChatConfigError, match=ENV_CONTEXTUALIZATION_ENABLED):
            load_chat_settings(flag_env("true"))
        monkeypatch.undo()
        approve_activation(monkeypatch)
        with pytest.raises(ChatConfigError, match=ENV_ANSWER_TAGS_ENABLED):
            load_chat_settings(tags_env("true"))

    def test_the_central_settings_path_reads_the_variable(self, monkeypatch):
        from app.core.config import Settings

        monkeypatch.setitem(Settings.model_config, "env_file", None)
        for name, value in {
            "DATABASE_URL": "postgresql://x:x@127.0.0.1:1/none",
            "SECRET_KEY": "k" * 40,
            **good_env(),
            ENV_ANSWER_TAGS_ENABLED: "true",
        }.items():
            monkeypatch.setenv(name, value)
        with pytest.raises(ChatConfigError, match="not approved"):
            load_chat_settings()
        approve_tags(monkeypatch)
        assert load_chat_settings().answer_tags_enabled is True
        monkeypatch.delenv(ENV_ANSWER_TAGS_ENABLED)
        assert load_chat_settings().answer_tags_enabled is False
