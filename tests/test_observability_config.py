"""O1.2: opt-in recorder configuration (loader, cached factory, isolation, import hygiene)."""

import ast
import builtins
import json
import os
import subprocess
import sys
import threading
import uuid
from collections.abc import Iterator, Mapping
from dataclasses import FrozenInstanceError
from pathlib import Path

import pytest

from app.core import observability_config
from app.core.jsonl_recorder import JsonlRecorder, NullRecorder
from app.core.observability_config import (
    ENV_JSONL_PATH,
    MAX_PATH_CHARS,
    ObservabilityConfig,
    ObservabilityConfigError,
    _reset_recorder_cache,
    get_recorder,
    load_observability_config,
)

REPO_ROOT = Path(__file__).resolve().parents[1]
MARKER = "SECRET-DIR"
# An absolute path on the current platform ("/SECRET-DIR/e.jsonl" or "C:\\SECRET-DIR\\e.jsonl").
ABS_WITH_MARKER = os.path.abspath(os.sep + MARKER + os.sep + "e.jsonl")


class Text(str):
    """A str subclass: must not be accepted where a plain str is required."""


class Leaky:
    def __repr__(self) -> str:
        return f"Leaky({MARKER})"

    __str__ = __repr__


class SpyEnviron(Mapping):
    """An environment that records which keys the loader asks for and refuses enumeration."""

    def __init__(self, data: dict[str, object]) -> None:
        self._data = data
        self.asked: list[str] = []

    def __getitem__(self, key):
        self.asked.append(key)
        return self._data[key]

    def __contains__(self, key):
        self.asked.append(key)
        return key in self._data

    def __iter__(self) -> Iterator[str]:
        raise AssertionError("the loader must not enumerate the environment")

    def __len__(self) -> int:
        raise AssertionError("the loader must not enumerate the environment")


def valid_event(**overrides: object) -> dict[str, object]:
    event: dict[str, object] = {
        "event": "chat_ask",
        "http_request_id": str(uuid.uuid4()),
        "chat_request_id": 7,
        "owner_id": 3,
        "conversation_id": 11,
        "outcome": "answered",
        "error_code": None,
        "failure_kind": None,
        "replayed": False,
        "http_status": 200,
        "duration_ms": 12.5,
    }
    event.update(overrides)
    return event


@pytest.fixture(autouse=True)
def clean(monkeypatch):
    """No observability variable and an empty recorder cache around every test."""
    monkeypatch.delenv(ENV_JSONL_PATH, raising=False)
    _reset_recorder_cache()
    yield
    _reset_recorder_cache()


@pytest.fixture
def target(tmp_path) -> str:
    return str(tmp_path / "events.jsonl")


# ------------------------------------------------------------------ 1. loader: disabled


def test_an_unset_variable_means_disabled():
    config = load_observability_config({})
    assert config == ObservabilityConfig(jsonl_path=None)
    assert config.enabled is False


def test_an_empty_variable_means_disabled():
    config = load_observability_config({ENV_JSONL_PATH: ""})
    assert config.jsonl_path is None
    assert config.enabled is False


def test_the_default_configuration_is_disabled():
    assert ObservabilityConfig().enabled is False


# ------------------------------------------------------------------ 2. loader: enabled


def test_a_valid_absolute_path_enables_recording(target):
    config = load_observability_config({ENV_JSONL_PATH: target})
    assert config.jsonl_path == target
    assert config.enabled is True


def test_spaces_inside_a_path_are_allowed(tmp_path):
    path = str(tmp_path / "my logs" / "events 1.jsonl")
    assert load_observability_config({ENV_JSONL_PATH: path}).jsonl_path == path


def test_the_longest_allowed_path_is_accepted():
    base = os.path.abspath(os.sep + "x")
    path = base + "a" * (MAX_PATH_CHARS - len(base))
    assert len(path) == MAX_PATH_CHARS
    assert load_observability_config({ENV_JSONL_PATH: path}).jsonl_path == path


def test_the_loader_reads_only_its_own_variable(target):
    environ = SpyEnviron(
        {ENV_JSONL_PATH: target, "DATABASE_URL": "x", "GROQ_API_KEY": "y", "CHAT_MODEL": "z"}
    )
    assert load_observability_config(environ).jsonl_path == target
    assert set(environ.asked) == {ENV_JSONL_PATH}


def test_an_unset_variable_asks_only_for_its_own_key():
    environ = SpyEnviron({"DATABASE_URL": "x"})
    assert load_observability_config(environ).enabled is False
    assert set(environ.asked) == {ENV_JSONL_PATH}


def test_the_default_source_is_the_process_environment(monkeypatch, target):
    assert load_observability_config().enabled is False
    monkeypatch.setenv(ENV_JSONL_PATH, target)
    assert load_observability_config().jsonl_path == target
    monkeypatch.setenv(ENV_JSONL_PATH, "")
    assert load_observability_config().enabled is False


def test_the_configuration_is_immutable(target):
    config = load_observability_config({ENV_JSONL_PATH: target})
    with pytest.raises(FrozenInstanceError):
        config.jsonl_path = "elsewhere"


# ------------------------------------------------------------------ 3. loader: rejected values

_MALFORMED = {
    "leading-space": " " + ABS_WITH_MARKER,
    "trailing-space": ABS_WITH_MARKER + " ",
    "trailing-newline": ABS_WITH_MARKER + "\n",
    "trailing-crlf": ABS_WITH_MARKER + "\r\n",
    "tab-prefix": "\t" + ABS_WITH_MARKER,
    "only-spaces": "   ",
    "only-newline": "\n",
    "nul": ABS_WITH_MARKER + "\x00",
    "bell": ABS_WITH_MARKER.replace("e.jsonl", "e\x07.jsonl"),
    "del": ABS_WITH_MARKER.replace("e.jsonl", "e\x7f.jsonl"),
    "wrapped-in-quotes": '"' + ABS_WITH_MARKER + '"',
    "quote-inside": ABS_WITH_MARKER.replace("e.jsonl", 'e".jsonl'),
    "relative-file": MARKER + "/e.jsonl",
    "relative-dot": "./" + MARKER + "/e.jsonl",
    "relative-parent": "../" + MARKER + "/e.jsonl",
    "relative-home": "~/" + MARKER + "/e.jsonl",
    "bare-name": MARKER,
    "drive-relative": "C:" + MARKER,
    "trailing-slash": ABS_WITH_MARKER + "/",
    "trailing-backslash": ABS_WITH_MARKER + "\\",
    "too-long": os.sep + MARKER + "a" * MAX_PATH_CHARS,
}


@pytest.mark.parametrize("value", list(_MALFORMED.values()), ids=list(_MALFORMED))
def test_a_malformed_value_is_rejected_without_leaking_it(value):
    with pytest.raises(ObservabilityConfigError) as caught:
        load_observability_config({ENV_JSONL_PATH: value})
    error = caught.value
    text = f"{error!s} {error!r} {error.args}"
    assert text.startswith("invalid observability configuration: OBSERVABILITY_JSONL_PATH ")
    assert str(error).startswith("invalid observability configuration: OBSERVABILITY_JSONL_PATH ")
    assert MARKER not in text
    assert error.__cause__ is None
    assert error.__suppress_context__ or error.__context__ is None


_BAD_TYPES = {
    "bytes": ABS_WITH_MARKER.encode(),
    "int": 5,
    "float": 1.5,
    "path-object": Path(ABS_WITH_MARKER),
    "list": [ABS_WITH_MARKER],
    "none": None,
    "str-subclass": Text(ABS_WITH_MARKER),
    "object-with-leaky-repr": Leaky(),
}


@pytest.mark.parametrize("value", list(_BAD_TYPES.values()), ids=list(_BAD_TYPES))
def test_a_non_string_value_is_rejected_without_leaking_it(value):
    with pytest.raises(ObservabilityConfigError) as caught:
        load_observability_config({ENV_JSONL_PATH: value})
    text = f"{caught.value!s} {caught.value!r} {caught.value.args}"
    assert str(caught.value).endswith("must be a string")
    assert MARKER not in text


def test_every_rejection_message_is_fixed_text_naming_the_variable():
    messages = set()
    for value in [*_MALFORMED.values(), *_BAD_TYPES.values()]:
        with pytest.raises(ObservabilityConfigError) as caught:
            load_observability_config({ENV_JSONL_PATH: value})
        messages.add(str(caught.value))
    assert len(messages) <= 6  # a handful of fixed rules, none built from the value
    assert all(ENV_JSONL_PATH in message for message in messages)


# ------------------------------------------------------------------ 4. factory: modes


def test_the_factory_returns_a_null_recorder_when_unset():
    assert type(get_recorder()) is NullRecorder


def test_the_factory_returns_a_null_recorder_when_empty(monkeypatch):
    monkeypatch.setenv(ENV_JSONL_PATH, "")
    assert type(get_recorder()) is NullRecorder


def test_the_factory_returns_a_jsonl_recorder_when_enabled(monkeypatch, target):
    monkeypatch.setenv(ENV_JSONL_PATH, target)
    assert type(get_recorder()) is JsonlRecorder


def test_the_enabled_recorder_writes_to_the_configured_path_only(monkeypatch, tmp_path, target):
    monkeypatch.setenv(ENV_JSONL_PATH, target)
    recorder = get_recorder()
    assert not Path(target).exists()  # nothing is created until record() is called

    assert recorder.record(valid_event()) is True

    assert [p.name for p in tmp_path.iterdir()] == ["events.jsonl"]
    lines = Path(target).read_text(encoding="utf-8").splitlines()
    assert len(lines) == 1
    record = json.loads(lines[0])
    assert record["schema_version"] == 1
    assert record["event"] == "chat_ask"


def test_the_disabled_recorder_writes_nothing(monkeypatch, tmp_path):
    monkeypatch.chdir(tmp_path)
    assert get_recorder().record(valid_event()) is False
    assert list(tmp_path.iterdir()) == []


# ------------------------------------------------------------------ 5. factory: caching


def test_the_factory_caches_a_disabled_recorder():
    assert get_recorder() is get_recorder()


def test_the_factory_caches_an_enabled_recorder(monkeypatch, target):
    monkeypatch.setenv(ENV_JSONL_PATH, target)
    assert get_recorder() is get_recorder()


def test_concurrent_first_calls_build_exactly_one_recorder(monkeypatch, target):
    monkeypatch.setenv(ENV_JSONL_PATH, target)
    threads = 16
    barrier = threading.Barrier(threads)
    seen: list[object] = []
    guard = threading.Lock()

    def work() -> None:
        barrier.wait()
        recorder = get_recorder()
        with guard:
            seen.append(recorder)

    workers = [threading.Thread(target=work) for _ in range(threads)]
    for worker in workers:
        worker.start()
    for worker in workers:
        worker.join(timeout=30)

    assert len(seen) == threads
    assert len({id(recorder) for recorder in seen}) == 1


# ------------------------------------------------------------------ 6. cache reset and changes


def test_a_cached_recorder_survives_an_environment_change_until_reset(monkeypatch, target):
    first = get_recorder()
    assert type(first) is NullRecorder

    monkeypatch.setenv(ENV_JSONL_PATH, target)
    assert get_recorder() is first  # still the cached one

    _reset_recorder_cache()
    second = get_recorder()
    assert type(second) is JsonlRecorder
    assert second is not first


def test_reset_restores_the_disabled_behaviour(monkeypatch, target):
    monkeypatch.setenv(ENV_JSONL_PATH, target)
    assert type(get_recorder()) is JsonlRecorder

    monkeypatch.delenv(ENV_JSONL_PATH)
    assert type(get_recorder()) is JsonlRecorder  # cached
    _reset_recorder_cache()
    assert type(get_recorder()) is NullRecorder


def test_reset_picks_up_a_new_path(monkeypatch, tmp_path):
    first_path = tmp_path / "a.jsonl"
    second_path = tmp_path / "b.jsonl"
    monkeypatch.setenv(ENV_JSONL_PATH, str(first_path))
    assert get_recorder().record(valid_event())

    monkeypatch.setenv(ENV_JSONL_PATH, str(second_path))
    _reset_recorder_cache()
    assert get_recorder().record(valid_event())

    assert first_path.exists()
    assert second_path.exists()
    assert len(first_path.read_text(encoding="utf-8").splitlines()) == 1
    assert len(second_path.read_text(encoding="utf-8").splitlines()) == 1


def test_resetting_an_empty_cache_is_harmless():
    _reset_recorder_cache()
    _reset_recorder_cache()
    assert type(get_recorder()) is NullRecorder


def test_the_reset_is_private_and_not_part_of_the_public_surface():
    assert "_reset_recorder_cache" not in observability_config.__all__
    assert all(not name.startswith("_") for name in observability_config.__all__)
    assert not hasattr(observability_config, "reset_recorder_cache")
    for name in observability_config.__all__:
        assert hasattr(observability_config, name)


# ------------------------------------------------------------------ 7. invalid configuration


def test_an_invalid_setting_raises_on_every_call_and_is_never_cached(monkeypatch, target):
    monkeypatch.setenv(ENV_JSONL_PATH, "relative/events.jsonl")
    with pytest.raises(ObservabilityConfigError):
        get_recorder()
    with pytest.raises(ObservabilityConfigError):
        get_recorder()

    monkeypatch.setenv(ENV_JSONL_PATH, target)  # corrected, and no reset needed
    assert type(get_recorder()) is JsonlRecorder


def test_an_invalid_setting_never_becomes_a_default_path_or_a_silent_null(
    monkeypatch, tmp_path
):
    work = tmp_path / "cwd"
    work.mkdir()
    monkeypatch.chdir(work)
    monkeypatch.setenv(ENV_JSONL_PATH, "events.jsonl")  # relative: refused, not resolved

    with pytest.raises(ObservabilityConfigError):
        get_recorder()

    assert list(work.iterdir()) == []
    assert list(tmp_path.iterdir()) == [work]


def test_a_failed_call_does_not_poison_the_cache_with_a_null_recorder(monkeypatch, target):
    monkeypatch.setenv(ENV_JSONL_PATH, '"quoted"')
    with pytest.raises(ObservabilityConfigError):
        get_recorder()
    monkeypatch.delenv(ENV_JSONL_PATH)
    assert type(get_recorder()) is NullRecorder
    _reset_recorder_cache()
    monkeypatch.setenv(ENV_JSONL_PATH, target)
    assert type(get_recorder()) is JsonlRecorder


# ------------------------------------------------------------------ 8. isolation between tests


def test_isolation_first_a_test_configures_and_caches_a_recorder(monkeypatch, target):
    monkeypatch.setenv(ENV_JSONL_PATH, target)
    assert type(get_recorder()) is JsonlRecorder


def test_isolation_then_the_next_test_starts_disabled_and_uncached():
    # Independent of order: whatever ran before, the autouse fixture left no variable and no cache.
    assert ENV_JSONL_PATH not in os.environ
    assert type(get_recorder()) is NullRecorder


# ------------------------------------------------------------------ 9. no file system activity


def _forbid(*args, **kwargs):
    raise AssertionError("the file system was used")


def test_loading_and_building_the_recorder_touch_no_file_system_api(monkeypatch, tmp_path):
    target_path = tmp_path / "missing_dir" / "events.jsonl"
    monkeypatch.setenv(ENV_JSONL_PATH, str(target_path))
    for module, name in (
        (builtins, "open"),
        (os, "open"),
        (os, "mkdir"),
        (os, "makedirs"),
        (os, "stat"),
        (os, "scandir"),
        (Path, "mkdir"),
        (Path, "touch"),
    ):
        monkeypatch.setattr(module, name, _forbid)

    config = load_observability_config()
    recorder = get_recorder()

    assert config.enabled is True
    assert type(recorder) is JsonlRecorder
    monkeypatch.undo()
    assert not target_path.parent.exists()
    assert list(tmp_path.iterdir()) == []


def test_no_directory_is_created_for_a_missing_parent(monkeypatch, tmp_path):
    target_path = tmp_path / "missing_dir" / "events.jsonl"
    monkeypatch.setenv(ENV_JSONL_PATH, str(target_path))
    recorder = get_recorder()
    assert recorder.record(valid_event()) is False  # the recorder never creates directories
    assert not target_path.parent.exists()


# ------------------------------------------------------------------ 10. import hygiene


def test_importing_the_module_does_nothing(tmp_path):
    target_path = tmp_path / "sub" / "events.jsonl"
    code = (
        "import json, sys; sys.path.insert(0, sys.argv[1]);"
        "import app.core.observability_config as m;"
        "names = ('app.core.config', 'app.core.database', 'sqlalchemy', 'pydantic_settings',"
        " 'langsmith', 'langgraph', 'torch', 'httpx', 'requests');"
        "print(json.dumps({'loaded': [n for n in names if n in sys.modules],"
        " 'cache_empty': m._RECORDER is None}))"
    )
    done = subprocess.run(
        [sys.executable, "-I", "-c", code, str(REPO_ROOT)],
        capture_output=True,
        text=True,
        timeout=60,
        check=False,
        env={**os.environ, ENV_JSONL_PATH: str(target_path)},
    )
    assert done.returncode == 0, done.stderr
    result = json.loads(done.stdout)
    assert result == {"loaded": [], "cache_empty": True}
    assert not target_path.parent.exists()


def test_the_module_imports_only_the_standard_library_and_the_recorder():
    source = Path(observability_config.__file__).read_text(encoding="utf-8")
    standard: set[str] = set()
    application: set[str] = set()
    for node in ast.walk(ast.parse(source)):
        if isinstance(node, ast.Import):
            standard.update(alias.name.split(".")[0] for alias in node.names)
        elif isinstance(node, ast.ImportFrom) and node.module:
            if node.module.split(".")[0] == "app":
                application.add(node.module)
            else:
                standard.add(node.module.split(".")[0])
    assert standard <= {"__future__", "collections", "dataclasses", "os", "re", "threading"}
    assert application == {"app.core.jsonl_recorder"}


# ------------------------------------------------------------------ 11. .env.example


def test_env_example_documents_the_variable_only_as_a_comment():
    text = (REPO_ROOT / ".env.example").read_text(encoding="utf-8")
    mentions = [line for line in text.splitlines() if ENV_JSONL_PATH in line]
    assert mentions
    assert all(line.lstrip().startswith("#") for line in mentions)
    assert not any(line.strip().startswith(ENV_JSONL_PATH + "=") for line in text.splitlines())
