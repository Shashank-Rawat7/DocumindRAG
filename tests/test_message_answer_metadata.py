"""CP5 step 4: answer metadata on ``messages``, checked without a database server.

Run with ``--noconftest``. The model, the migration's structure, its generated SQL and the
smoke CLI's pinned head are checked. The CHECK expressions are exercised in an in-memory
SQLite table: that tests their logic, NOT PostgreSQL. The real upgrade, downgrade and
constraints are covered by ``test_chat_migration_roundtrip.py`` and ``test_chat_schema.py``,
which need the test databases.
"""

import importlib.util
import os
import sqlite3
import subprocess
import sys
from pathlib import Path

import pytest
import sqlalchemy as sa
from alembic.config import Config
from alembic.script import ScriptDirectory

from app.models.message import Message
from app.rag import chat_smoke_cli
from app.rag.chat_answer_tags import ANSWER_FORMAT, AnswerSource, AttributionIssue

PROJECT_ROOT = Path(__file__).resolve().parent.parent
PREVIOUS = "d5b9e2a71c64"
COLUMNS = ("answer_source", "answer_format", "attribution_issue")


def script_directory():
    return ScriptDirectory.from_config(Config(str(PROJECT_ROOT / "alembic.ini")))


[HEAD] = script_directory().get_heads()


def load_migration():
    path = Path(script_directory().get_revision(HEAD).path)
    spec = importlib.util.spec_from_file_location("migration_11_under_test", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


MIGRATION = load_migration()


def model_checks():
    return {
        c.name: str(c.sqltext)
        for c in Message.__table__.constraints
        if isinstance(c, sa.CheckConstraint)
    }


# ---------- model ----------


@pytest.mark.parametrize("name", COLUMNS)
def test_the_columns_are_nullable_strings_without_a_default(name):
    column = Message.__table__.c[name]
    assert type(column.type) is sa.String and column.nullable
    assert column.default is None and column.server_default is None


def test_the_model_and_the_migration_declare_the_same_constraints():
    checks = model_checks()
    assert {name: checks[name] for name, _ in MIGRATION.CHECKS} == dict(
        MIGRATION.CHECKS
    )
    assert len(checks) == 3 + len(MIGRATION.CHECKS)  # three older ones
    assert MIGRATION.COLUMNS == COLUMNS


def test_format_and_issue_codes_are_not_listed_in_the_database():
    text = " ".join(condition for _, condition in MIGRATION.CHECKS)
    assert ANSWER_FORMAT not in text
    assert not any(f"'{issue.value}'" in text for issue in AttributionIssue)


# ---------- constraint logic (SQLite stand-in) ----------


@pytest.fixture
def table():
    checks = ", ".join(f"CONSTRAINT {n} CHECK ({c})" for n, c in MIGRATION.CHECKS)
    connection = sqlite3.connect(":memory:")
    connection.execute(
        "CREATE TABLE messages (role TEXT NOT NULL, answer_source TEXT, "
        f"answer_format TEXT, attribution_issue TEXT, {checks})"
    )
    yield connection
    connection.close()


def insert(connection, role, source=None, fmt=None, issue=None):
    connection.execute(
        "INSERT INTO messages VALUES (?, ?, ?, ?)", (role, source, fmt, issue)
    )


@pytest.mark.parametrize(
    "row",
    [
        ("user",),
        ("assistant",),
        *[
            ("assistant", source.value, ANSWER_FORMAT)
            for source in AnswerSource
            if source is not AnswerSource.UNLABELLED
        ],
        *[
            ("assistant", "unlabelled", ANSWER_FORMAT, issue.value)
            for issue in AttributionIssue
        ],
        # not listed in the database on purpose
        ("assistant", "documents", "tags-v2"),
        ("assistant", "unlabelled", "tags-v2", "a_later_code"),
    ],
)
def test_consistent_rows_are_accepted(table, row):
    insert(table, *row)


@pytest.mark.parametrize(
    "row",
    [
        ("user", "documents", ANSWER_FORMAT),
        ("user", "unlabelled", ANSWER_FORMAT, "no_citation"),
        ("user", None, ANSWER_FORMAT),
        ("assistant", "documents"),
        ("assistant", None, ANSWER_FORMAT),
        ("assistant", None, None, "no_citation"),
        ("assistant", None, ANSWER_FORMAT, "no_citation"),
        ("assistant", "unlabelled", ANSWER_FORMAT),
        ("assistant", "unlabelled", None, "no_citation"),
        ("assistant", "documents", ANSWER_FORMAT, "no_citation"),
        ("assistant", "unknown", ANSWER_FORMAT, "no_citation"),
        ("assistant", "web", ANSWER_FORMAT),
        ("assistant", "Documents", ANSWER_FORMAT),
        ("assistant", "", ANSWER_FORMAT),
    ],
)
def test_inconsistent_rows_are_rejected(table, row):
    with pytest.raises(sqlite3.IntegrityError):
        insert(table, *row)


# ---------- migration structure ----------


def test_it_is_the_single_head_after_the_previous_revision():
    assert MIGRATION.revision == HEAD and MIGRATION.down_revision == PREVIOUS


class FakeOp:
    def __init__(self, rows=0):
        self.log, self.rows = [], rows

    def add_column(self, table, column):
        self.log.append(("add_column", table, column.name, column.nullable))
        assert column.server_default is None and type(column.type) is sa.String

    def create_check_constraint(self, name, table, condition):
        self.log.append(("create_check", table, name))

    def drop_constraint(self, name, table, type_):
        self.log.append(("drop_check", table, name))

    def drop_column(self, table, name):
        self.log.append(("drop_column", table, name))

    def get_bind(self):
        return self

    def exec_driver_sql(self, statement):
        self.log.append(("sql", statement))
        return self

    def scalar_one(self):
        return self.rows


def run_step(monkeypatch, step, rows=0):
    fake = FakeOp(rows)
    monkeypatch.setattr(MIGRATION, "op", fake)
    getattr(MIGRATION, step)()
    return fake.log


def test_upgrade_adds_only_the_columns_and_constraints(monkeypatch):
    assert run_step(monkeypatch, "upgrade") == [
        *[("add_column", "messages", name, True) for name in COLUMNS],
        *[("create_check", "messages", name) for name, _ in MIGRATION.CHECKS],
    ]


def test_downgrade_locks_counts_then_drops(monkeypatch):
    log = run_step(monkeypatch, "downgrade")
    assert log[0] == ("sql", "LOCK TABLE messages IN ACCESS EXCLUSIVE MODE")
    assert log[1][1].startswith("SELECT count(*) FROM messages WHERE ")
    assert all(f"{name} IS NOT NULL" in log[1][1] for name in COLUMNS)
    assert log[2:] == [
        *[("drop_check", "messages", n) for n, _ in reversed(MIGRATION.CHECKS)],
        *[("drop_column", "messages", n) for n in reversed(COLUMNS)],
    ]


@pytest.mark.parametrize("rows", [1, 250])
def test_downgrade_refuses_to_lose_metadata(monkeypatch, rows):
    fake = FakeOp(rows)
    monkeypatch.setattr(MIGRATION, "op", fake)
    with pytest.raises(RuntimeError, match=f"cannot downgrade: {rows} message row"):
        MIGRATION.downgrade()
    assert [entry[0] for entry in fake.log] == ["sql", "sql"]  # nothing was dropped


def test_the_generated_upgrade_sql_touches_only_messages():
    """Alembic's offline mode writes SQL and opens no connection."""
    env = {**os.environ, "DATABASE_URL": "postgresql://x:x@127.0.0.1:1/offline"}
    result = subprocess.run(
        [sys.executable, "-m", "alembic", "upgrade", f"{PREVIOUS}:{HEAD}", "--sql"],
        cwd=PROJECT_ROOT,
        env=env,
        capture_output=True,
        text=True,
        check=True,
    )
    sql = "\n".join(
        line for line in result.stdout.splitlines() if not line.startswith("--")
    )
    statements = [" ".join(part.split()) for part in sql.split(";") if part.strip()]
    statements = [s for s in statements if s not in ("BEGIN", "COMMIT")]
    altered = [s for s in statements if s.startswith("ALTER TABLE")]
    assert len(altered) == 6 and all(
        s.startswith("ALTER TABLE messages ") for s in altered
    )
    assert [s.split()[3:5] for s in altered[:3]] == [["ADD", "COLUMN"]] * 3
    assert not any("NOT NULL" in s.split("ADD COLUMN")[1] for s in altered[:3])
    [version] = [s for s in statements if s not in altered]
    assert version.startswith("UPDATE alembic_version") and HEAD in version


# ---------- smoke CLI ----------


def test_the_smoke_cli_pins_the_current_head():
    assert chat_smoke_cli.DEFAULT_CONTRACT.migration_head == HEAD
