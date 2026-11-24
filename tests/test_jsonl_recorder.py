"""O1.1: the JSONL recorder core (schema, encoding, failure handling, thread safety)."""

import ast
import json
import logging
import subprocess
import sys
import threading
import uuid
from datetime import datetime, timedelta, timezone
from decimal import Decimal
from pathlib import Path

import pytest

from app.core import jsonl_recorder
from app.core.jsonl_recorder import (
    ERROR_CODES,
    EVENT_CHAT_ASK,
    FAILURE_KINDS,
    OUTCOMES,
    SCHEMA_VERSION,
    EventValidationError,
    JsonlRecorder,
    NullRecorder,
    encode_event,
    validate_event,
)
from app.rag import chat_error_codes

REPO_ROOT = Path(__file__).resolve().parents[1]
FIXED_NOW = datetime(2026, 11, 24, 3, 16, 0, 123456, tzinfo=timezone.utc)  # noqa: UP017 - Python 3.10
NAIVE_NOW = FIXED_NOW.replace(tzinfo=None)
SCHEMA_FIELDS = (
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
)
NULLABLE_FIELDS = ("chat_request_id", "conversation_id", "error_code", "failure_kind")


class Text(str):
    """A str subclass: must not be accepted where a plain str is required."""


class Number(int):
    """An int subclass: must not be accepted where a plain int is required."""


def fixed_clock() -> datetime:
    return FIXED_NOW


def valid_event(**overrides: object) -> dict[str, object]:
    event: dict[str, object] = {
        "event": EVENT_CHAT_ASK,
        "http_request_id": str(uuid.uuid4()),
        "chat_request_id": 7,
        "owner_id": 3,
        "conversation_id": 11,
        "outcome": "answered",
        "error_code": None,
        "failure_kind": None,
        "replayed": False,
        "http_status": 200,
        "duration_ms": 1234.5,
    }
    event.update(overrides)
    return event


def read_lines(path: Path) -> list[str]:
    raw = path.read_bytes()
    assert raw.endswith(b"\n")
    return raw.decode("utf-8").split("\n")[:-1]


@pytest.fixture
def log_file(tmp_path: Path) -> Path:
    return tmp_path / "events.jsonl"


# ------------------------------------------------------------------ 1. schema: accepted events


def test_a_valid_event_is_accepted_and_returned_as_a_copy():
    event = valid_event()
    clean = validate_event(event)
    assert clean == event
    assert clean is not event


@pytest.mark.parametrize("field", NULLABLE_FIELDS)
def test_nullable_fields_accept_none(field):
    assert validate_event(valid_event(**{field: None}))[field] is None


def test_every_vocabulary_member_is_accepted():
    for outcome in OUTCOMES:
        validate_event(valid_event(outcome=outcome))
    for code in ERROR_CODES:
        validate_event(valid_event(error_code=code))
    for kind in FAILURE_KINDS:
        validate_event(valid_event(failure_kind=kind))


@pytest.mark.parametrize("duration", [0, 0.0, 1, 12.34, 86_400_000, 86_400_000.0])
def test_duration_bounds_are_accepted(duration):
    validate_event(valid_event(duration_ms=duration))


@pytest.mark.parametrize("value", [1, 2**31 - 1])
def test_id_bounds_are_accepted(value):
    validate_event(valid_event(owner_id=value, chat_request_id=value, conversation_id=value))


@pytest.mark.parametrize("status", [100, 200, 599])
def test_status_bounds_are_accepted(status):
    validate_event(valid_event(http_status=status))


# ------------------------------------------------------------------ 2. schema: rejected events


@pytest.mark.parametrize("field", SCHEMA_FIELDS)
def test_a_missing_field_is_rejected_by_name(field):
    event = valid_event()
    del event[field]
    with pytest.raises(EventValidationError) as caught:
        validate_event(event)
    assert caught.value.reason == "missing_field"
    assert caught.value.field == field


@pytest.mark.parametrize(
    "extra",
    ["schema_version", "recorded_at", "question", "answer", "text", "user_email", "Event"],
)
def test_unknown_fields_are_rejected_including_the_reserved_ones(extra):
    with pytest.raises(EventValidationError) as caught:
        validate_event(valid_event(**{extra: 1}))
    assert caught.value.reason == "unknown_field"
    assert caught.value.field is None


def test_a_non_string_key_is_rejected():
    event = valid_event()
    event[5] = "x"
    with pytest.raises(EventValidationError) as caught:
        validate_event(event)
    assert caught.value.reason == "unknown_field"


@pytest.mark.parametrize(
    "kind",
    [None, "", "chat", "CHAT_ASK", "chat_ask ", 5, b"chat_ask", Text("chat_ask"), ["chat_ask"]],
)
def test_an_unknown_or_malformed_event_type_is_rejected(kind):
    event = valid_event()
    event["event"] = kind
    with pytest.raises(EventValidationError) as caught:
        validate_event(event)
    assert caught.value.reason == "unknown_event"


def test_an_event_without_a_type_is_rejected():
    event = valid_event()
    del event["event"]
    with pytest.raises(EventValidationError) as caught:
        validate_event(event)
    assert caught.value.reason == "unknown_event"


@pytest.mark.parametrize("value", [None, "text", 5, [("event", "chat_ask")], object(), b"{}"])
def test_a_non_mapping_event_is_rejected(value):
    with pytest.raises(EventValidationError) as caught:
        validate_event(value)
    assert caught.value.reason == "not_a_mapping"


_GOOD_UUID = str(uuid.uuid4())
_BAD_VALUES: dict[str, list[object]] = {
    "http_request_id": [
        None,
        "",
        "not-a-uuid",
        "x" * 36,
        _GOOD_UUID.upper(),
        _GOOD_UUID.replace("-", ""),
        "{" + _GOOD_UUID[1:-1] + "}",
        " " + _GOOD_UUID[1:],
        _GOOD_UUID + "\n",
        Text(_GOOD_UUID),
        _GOOD_UUID.encode(),
        uuid.UUID(_GOOD_UUID),
        5,
    ],
    "chat_request_id": [0, -1, 2**31, True, 1.0, "1", b"1", Number(1), Decimal(1), object()],
    "owner_id": [None, 0, -1, 2**31, True, False, 1.0, "1", Number(1), [1], {"a": 1}],
    "conversation_id": [0, -1, 2**31, True, 1.5, "1", Number(1), (1,)],
    "outcome": [
        None,
        "",
        "Answered",
        "answered ",
        "answered\n",
        "what is the capital of France?",
        "SECRET text with spaces",
        Text("answered"),
        b"answered",
        1,
        object(),
    ],
    "error_code": ["", "oops", "internal_error ", Text("internal_error"), 5, ["internal_error"]],
    "failure_kind": ["", "other", Text("unexpected"), 0, {"unexpected": 1}],
    "replayed": [None, 0, 1, "true", "False", [], object()],
    "http_status": [None, 99, 600, 0, -200, True, 200.0, "200", Number(200), Decimal(200)],
    "duration_ms": [
        None,
        -1,
        -0.001,
        86_400_001,
        float("nan"),
        float("inf"),
        float("-inf"),
        True,
        "1.5",
        Decimal("1.5"),
        Number(5),
        10**400,
        [1],
    ],
}
_BAD_CASES = [
    pytest.param(field, value, id=f"{field}-{index}")
    for field, values in _BAD_VALUES.items()
    for index, value in enumerate(values)
]


@pytest.mark.parametrize(("field", "value"), _BAD_CASES)
def test_an_invalid_value_is_rejected_by_field_name(field, value):
    with pytest.raises(EventValidationError) as caught:
        validate_event(valid_event(**{field: value}))
    assert caught.value.reason == "invalid_value"
    assert caught.value.field == field


@pytest.mark.parametrize(
    "field", ["http_request_id", "owner_id", "outcome", "replayed", "http_status"]
)
def test_non_nullable_fields_reject_none(field):
    with pytest.raises(EventValidationError) as caught:
        validate_event(valid_event(**{field: None}))
    assert caught.value.reason == "invalid_value"


def test_validation_errors_never_contain_a_value_or_an_unknown_key():
    secret_value = "SECRET-VALUE-XYZ the user's question"
    secret_key = "SECRET-KEY-XYZ"
    with pytest.raises(EventValidationError) as bad_value:
        validate_event(valid_event(outcome=secret_value))
    with pytest.raises(EventValidationError) as bad_key:
        validate_event(valid_event(**{secret_key: "v"}))
    for caught in (bad_value, bad_key):
        text = f"{caught.value!s} {caught.value!r} {caught.value.args}"
        assert "SECRET" not in text
        assert "question" not in text


def test_the_input_is_never_mutated():
    event = valid_event()
    snapshot = dict(event)
    validate_event(event)
    encode_event(event, recorded_at=FIXED_NOW)
    assert event == snapshot


# ------------------------------------------------------------------ 3. vocabularies


def _enum_values(path: Path, class_name: str) -> set[str]:
    """String members of an Enum class, read from source so no heavy import is needed."""
    tree = ast.parse(path.read_text(encoding="utf-8"))
    for node in tree.body:
        if isinstance(node, ast.ClassDef) and node.name == class_name:
            return {
                statement.value.value
                for statement in node.body
                if isinstance(statement, ast.Assign)
                and isinstance(statement.value, ast.Constant)
                and isinstance(statement.value.value, str)
            }
    raise AssertionError(f"class {class_name} not found in {path.name}")


def test_outcomes_are_the_pipeline_outcomes_plus_the_two_endpoint_outcomes():
    pipeline = REPO_ROOT / "app" / "rag" / "chat_pipeline.py"
    expected = _enum_values(pipeline, "PipelineOutcome") | {
        "registration_refused",
        "unhandled_exception",
    }
    assert set(OUTCOMES) == expected


def test_failure_kinds_are_the_pipeline_failure_kinds():
    pipeline = REPO_ROOT / "app" / "rag" / "chat_pipeline.py"
    assert set(FAILURE_KINDS) == _enum_values(pipeline, "FailureKind")


def test_error_codes_are_the_chat_error_codes():
    assert set(ERROR_CODES) == set(chat_error_codes.ALL_ERROR_CODES)


# ------------------------------------------------------------------ 4. encoding


def test_a_record_is_one_compact_sorted_utf8_line_with_the_reserved_fields():
    event = valid_event(error_code="quota_exceeded", outcome="failed", failure_kind="unexpected")
    data = encode_event(event, recorded_at=FIXED_NOW)

    assert isinstance(data, bytes)
    assert data.endswith(b"\n")
    assert data.count(b"\n") == 1
    text = data.decode("utf-8")
    assert not text.startswith("\ufeff")
    assert ": " not in text  # compact separators
    assert ", " not in text

    record = json.loads(text)
    assert list(record) == sorted(record)
    assert record["schema_version"] == SCHEMA_VERSION == 1
    assert type(record["schema_version"]) is int
    assert record["recorded_at"] == "2026-11-24T03:16:00.123Z"
    assert {k: v for k, v in record.items() if k not in ("schema_version", "recorded_at")} == event


def test_the_timestamp_is_converted_to_utc():
    ist = timezone(timedelta(hours=5, minutes=30))
    moment = datetime(2026, 11, 24, 8, 46, 0, 500000, tzinfo=ist)
    record = json.loads(encode_event(valid_event(), recorded_at=moment))
    assert record["recorded_at"] == "2026-11-24T03:16:00.500Z"


@pytest.mark.parametrize("moment", [NAIVE_NOW, "2026-11-24", None, 1.0])
def test_a_naive_or_non_datetime_clock_value_is_rejected(moment):
    with pytest.raises(EventValidationError) as caught:
        encode_event(valid_event(), recorded_at=moment)
    assert caught.value.reason == "invalid_clock"


def test_an_invalid_event_is_never_encoded():
    with pytest.raises(EventValidationError):
        encode_event(valid_event(outcome="free text"), recorded_at=FIXED_NOW)


def test_free_text_with_newlines_or_quotes_cannot_reach_a_line():
    for hostile in ('answered"\n{"x":1}', "a\nb", "\u2028", "\u00e9"):
        with pytest.raises(EventValidationError):
            encode_event(valid_event(outcome=hostile), recorded_at=FIXED_NOW)


# ------------------------------------------------------------------ 5. the file recorder


def test_record_appends_one_complete_line_per_event_in_order(log_file):
    recorder = JsonlRecorder(log_file, clock=fixed_clock)
    events = [valid_event(chat_request_id=n) for n in (1, 2, 3)]

    assert [recorder.record(event) for event in events] == [True, True, True]

    lines = read_lines(log_file)
    assert len(lines) == 3
    parsed = [json.loads(line) for line in lines]
    assert [p["chat_request_id"] for p in parsed] == [1, 2, 3]
    assert all(p["schema_version"] == 1 for p in parsed)
    assert all(p["recorded_at"] == "2026-11-24T03:16:00.123Z" for p in parsed)
    assert b"\r" not in log_file.read_bytes()


def test_the_default_clock_gives_a_utc_timestamp(log_file):
    assert JsonlRecorder(log_file).record(valid_event())
    stamp = json.loads(read_lines(log_file)[0])["recorded_at"]
    assert stamp.endswith("Z")
    parsed = datetime.fromisoformat(stamp)
    assert abs((datetime.now(timezone.utc) - parsed).total_seconds()) < 60  # noqa: UP017 - Python 3.10


def test_an_existing_file_is_appended_to_never_truncated(log_file):
    log_file.write_bytes(b'{"previous":1}\n')
    JsonlRecorder(log_file, clock=fixed_clock).record(valid_event())
    lines = read_lines(log_file)
    assert lines[0] == '{"previous":1}'
    assert len(lines) == 2


def test_a_deleted_file_is_recreated_on_the_next_record(log_file):
    recorder = JsonlRecorder(log_file, clock=fixed_clock)
    assert recorder.record(valid_event())
    log_file.unlink()
    assert recorder.record(valid_event())
    assert len(read_lines(log_file)) == 1


def test_the_constructor_touches_nothing(tmp_path):
    target = tmp_path / "missing_dir" / "events.jsonl"
    JsonlRecorder(target)
    assert not target.exists()
    assert not target.parent.exists()
    assert list(tmp_path.iterdir()) == []


def test_parent_directories_are_never_created(tmp_path):
    target = tmp_path / "missing_dir" / "events.jsonl"
    assert JsonlRecorder(target).record(valid_event()) is False
    assert not target.parent.exists()


@pytest.mark.parametrize(
    "bad_event",
    [
        valid_event(outcome="a free text question?"),
        {**valid_event(), "question": "what?"},
        {"event": "chat_ask"},
        None,
        "text",
        object(),
    ],
)
def test_an_invalid_event_returns_false_writes_nothing_and_does_not_raise(log_file, bad_event):
    assert JsonlRecorder(log_file).record(bad_event) is False
    assert not log_file.exists()


def test_a_path_object_is_accepted(tmp_path):
    assert JsonlRecorder(tmp_path / "p.jsonl", clock=fixed_clock).record(valid_event())


@pytest.mark.parametrize("bad", [None, 5, b"events.jsonl", ["a"], object()])
def test_a_wrong_path_type_is_a_type_error_without_the_value(bad):
    with pytest.raises(TypeError) as caught:
        JsonlRecorder(bad)
    assert "events" not in str(caught.value)


@pytest.mark.parametrize("bad", ["", "a\x00b"])
def test_an_empty_or_nul_path_is_a_value_error_with_a_fixed_message(bad):
    expected = "path must be a non-empty string without NUL characters"
    with pytest.raises(ValueError, match=expected) as caught:
        JsonlRecorder(bad)
    assert str(caught.value) == expected  # the value itself is not part of the message


# ------------------------------------------------------------------ 6. failures never escape


def test_a_failing_write_returns_false_and_logs_only_the_class_name(
    log_file, monkeypatch, caplog
):
    secret_path = str(log_file)

    def boom(self, data):
        raise OSError(f"cannot write {secret_path} SECRET-MESSAGE")

    monkeypatch.setattr(JsonlRecorder, "_append", boom)
    caplog.set_level(logging.DEBUG)

    assert JsonlRecorder(log_file).record(valid_event()) is False

    records = [r for r in caplog.records if r.name == "documind"]
    assert len(records) == 1
    assert records[0].levelno == logging.WARNING
    assert records[0].getMessage() == "jsonl recorder failed: OSError"
    assert records[0].exc_info is None
    assert "SECRET" not in caplog.text
    assert secret_path not in caplog.text


def test_a_real_file_system_failure_is_swallowed_without_leaking_the_path(tmp_path, caplog):
    caplog.set_level(logging.DEBUG)
    directory_as_file = tmp_path  # opening a directory for appending fails on every platform
    under_a_file = tmp_path / "plain.txt"
    under_a_file.write_text("x", encoding="utf-8")

    assert JsonlRecorder(directory_as_file).record(valid_event()) is False
    assert JsonlRecorder(under_a_file / "events.jsonl").record(valid_event()) is False

    messages = [r.getMessage() for r in caplog.records if r.name == "documind"]
    assert len(messages) == 2
    assert all(m.startswith("jsonl recorder failed: ") for m in messages)
    assert str(tmp_path) not in caplog.text
    assert "plain.txt" not in caplog.text


def test_an_invalid_event_logs_only_the_error_class(log_file, caplog):
    caplog.set_level(logging.DEBUG)
    JsonlRecorder(log_file).record(valid_event(outcome="SECRET free text"))
    messages = [r.getMessage() for r in caplog.records if r.name == "documind"]
    assert messages == ["jsonl recorder failed: EventValidationError"]
    assert "SECRET" not in caplog.text


def test_a_failing_or_invalid_clock_does_not_raise(log_file):
    def broken_clock():
        raise RuntimeError("clock SECRET")

    assert JsonlRecorder(log_file, clock=broken_clock).record(valid_event()) is False
    naive = JsonlRecorder(log_file, clock=lambda: NAIVE_NOW)
    assert naive.record(valid_event()) is False
    assert not log_file.exists()


def test_a_logging_failure_does_not_escape(log_file, monkeypatch):
    def broken_warning(*args, **kwargs):
        raise RuntimeError("logging is broken")

    monkeypatch.setattr(jsonl_recorder.logger, "warning", broken_warning)
    assert JsonlRecorder(log_file).record(valid_event(outcome="bad")) is False


@pytest.mark.parametrize("signal", [KeyboardInterrupt, SystemExit])
def test_interpreter_exit_signals_are_not_swallowed(log_file, signal):
    def clock():
        raise signal()

    with pytest.raises(signal):
        JsonlRecorder(log_file, clock=clock).record(valid_event())


def test_a_recorder_failure_does_not_change_what_the_caller_computes(tmp_path):
    recorder = JsonlRecorder(tmp_path / "no_such_dir" / "e.jsonl")

    def handler() -> str:
        recorder.record(valid_event())
        return "response"

    assert handler() == "response"


# ------------------------------------------------------------------ 7. thread safety


def test_concurrent_writers_never_interleave_or_lose_lines(log_file):
    threads, per_thread = 16, 40
    first = JsonlRecorder(log_file)
    second = JsonlRecorder(log_file)  # a second instance on the same file shares the lock
    barrier = threading.Barrier(threads)
    sent: list[str] = []
    results: list[bool] = []
    guard = threading.Lock()

    def work(index: int) -> None:
        recorder = first if index % 2 == 0 else second
        barrier.wait()
        for _ in range(per_thread):
            event = valid_event(owner_id=index + 1)
            ok = recorder.record(event)
            with guard:
                sent.append(event["http_request_id"])
                results.append(ok)

    workers = [threading.Thread(target=work, args=(i,)) for i in range(threads)]
    for worker in workers:
        worker.start()
    for worker in workers:
        worker.join(timeout=60)
    assert not any(worker.is_alive() for worker in workers)

    assert all(results)
    assert len(results) == threads * per_thread
    parsed = [json.loads(line) for line in read_lines(log_file)]  # every line is whole JSON
    assert len(parsed) == threads * per_thread
    assert sorted(p["http_request_id"] for p in parsed) == sorted(sent)


# ------------------------------------------------------------------ 8. NullRecorder


def test_the_null_recorder_writes_nothing_and_never_raises(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    recorder = NullRecorder()
    assert recorder.record(valid_event()) is False
    assert recorder.record({"anything": object()}) is False
    assert recorder.record(None) is False
    assert list(tmp_path.iterdir()) == []


def test_both_recorders_share_the_record_interface(log_file):
    for recorder in (NullRecorder(), JsonlRecorder(log_file)):
        assert callable(recorder.record)
        assert isinstance(recorder.record(valid_event()), bool)


# ------------------------------------------------------------------ 9. module hygiene


def test_the_module_imports_only_the_standard_library():
    source = Path(jsonl_recorder.__file__).read_text(encoding="utf-8")
    imported: set[str] = set()
    for node in ast.walk(ast.parse(source)):
        if isinstance(node, ast.Import):
            imported.update(alias.name.split(".")[0] for alias in node.names)
        elif isinstance(node, ast.ImportFrom) and node.module:
            imported.add(node.module.split(".")[0])
    allowed = {
        "__future__", "collections", "contextlib", "datetime", "json", "logging",
        "os", "threading", "typing", "uuid",
    }  # fmt: skip
    assert imported <= allowed, imported - allowed


def test_importing_the_module_loads_no_application_settings_or_network_libraries():
    code = (
        "import sys; sys.path.insert(0, sys.argv[1]); import app.core.jsonl_recorder;"
        "names = ('app.core.config', 'sqlalchemy', 'langsmith', 'langgraph', 'torch',"
        " 'httpx', 'requests');"
        "print([n for n in names if n in sys.modules])"
    )
    done = subprocess.run(
        [sys.executable, "-I", "-c", code, str(REPO_ROOT)],
        capture_output=True,
        text=True,
        timeout=60,
        check=False,
    )
    assert done.returncode == 0, done.stderr
    assert done.stdout.strip() == "[]"


def test_the_docstring_states_the_multi_process_limit():
    doc = " ".join((jsonl_recorder.__doc__ or "").split())
    assert "does NOT provide multi-process synchronization" in doc
