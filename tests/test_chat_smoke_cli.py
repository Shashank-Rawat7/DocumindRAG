"""C9.7: the smoke-test CLI, offline. No Groq call is ever made.

Runs against documind_test with a fake embedder and a fake provider that talks to an
``httpx.MockTransport`` THROUGH the CLI's own capturing client, so the transport-level cap and capture
are exercised for real. The safety logic (static gates, tracing guard, validation, the production
retrievable_filter, the pipeline, the services) is never replaced: only the network, the embedder
model and the application configuration are injected.
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import replace
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import httpx
import numpy as np
import pytest
from pydantic import SecretStr
from sqlalchemy.orm import Session

import app.rag.chat_smoke_cli as cli
from app.core.chat_config import MAX_COMPLETION_TOKENS, ChatSettings
from app.core.database import engine
from app.rag import chat_error_codes as codes
from app.rag.chat_pipeline import PipelineOutcome, PipelineResult
from app.rag.chat_provider import (
    ProviderResult,
    completed,
    normalize_usage,
    rate_limited,
    rejected,
    uncertain,
    unusable,
)
from app.rag.chat_request_registration import RegistrationOutcome, RegistrationResult
from app.rag.chat_smoke_cli import (
    APPROVED_QUESTION,
    DEFAULT_CONTRACT,
    EXIT_FAILURE,
    EXIT_OK,
    EXIT_REFUSED,
    EXIT_UNCERTAIN,
    Deps,
    Submission,
)
from tests.chat_invariants import assert_every_request_valid
from tests.chat_pipeline_db import execute, make_user, rows

API_KEY = "gsk_TESTKEY_abcdef0123456789"
DB_PASSWORD = "SECRETPW123456"
REASONING = "REASONING-MUST-NOT-LEAK"
EMBEDDING_ID = "test-embedder@" + "a" * 40
ANSWER = "Replication is handled by the cluster [1]. A single process runs per container [2]."
SETTINGS = ChatSettings(
    groq_api_key=SecretStr(API_KEY), daily_token_limit=10_000_000, model="test-model"
)
GIT = {"commit": "c" * 40, "tracked_modified_files": 0}


# ------------------------------------------------------------------------------ fakes


class FakeEmbedder:
    embedding_id = EMBEDDING_ID

    def __init__(self, fail_signature: bool = False) -> None:
        self.fail_signature = fail_signature
        self.queries = 0

    def signature_fields(self):
        if self.fail_signature:
            raise OSError("SECRET-EMBEDDER-DETAIL")
        return {"embedding_dim": 384}

    def embed_passages(self, texts):
        return np.ones((len(texts), 384), dtype=np.float32)

    def embed_query(self, text):
        self.queries += 1
        vector = np.zeros(384, dtype=np.float32)
        vector[0] = 1.0
        return vector


def vector_literal(index: int) -> str:
    values = [0.0] * 384
    values[0] = 1.0
    values[1] = 0.1 * index
    return "[" + ",".join(str(v) for v in values) + "]"


def seed_documents(
    owner: int,
    *,
    filename: str,
    description: str,
    text_len: int,
    chunks: int,
    embedding_id: str = EMBEDDING_ID,
    source_version: int = 1,
) -> tuple[int, list[int]]:
    document = execute(
        "INSERT INTO documents (filename, description, extracted_text, owner_id, source_version, source_sha256,"
        " indexing_status, indexed_source_version, indexed_signature, indexed_embedding_id, indexed_at)"
        " VALUES (:f, :d, :t, :o, :sv, :s, 'indexed', 1, 'sig', :e, now()) RETURNING id",
        f=filename,
        d=description,
        t="x" * text_len,
        o=owner,
        s="b" * 64,
        sv=source_version,
        e=embedding_id,
    ).scalar_one()
    ids = []
    for i in range(chunks):
        body = f"chunk number {i}"
        ids.append(
            execute(
                "INSERT INTO document_chunks (document_id, chunk_index, start_offset, end_offset, text, span_sha256,"
                " embedding) VALUES (:d, :i, :s, :e, :t, :h, CAST(:v AS vector)) RETURNING id",
                d=document,
                i=i,
                s=i * 100,
                e=i * 100 + len(body),
                t=body,
                h=hashlib.sha256(body.encode()).hexdigest(),
                v=vector_literal(i),
            ).scalar_one()
        )
    return document, ids


def ok_body(
    content: str = ANSWER,
    prompt: int = 700,
    completion: int = 60,
    *,
    choices: int = 1,
    finish: str = "stop",
    usage: bool = True,
    total: int | None | str = "auto",
) -> dict[str, Any]:
    choice = {
        "index": 0,
        "finish_reason": finish,
        "message": {"role": "assistant", "content": content, "reasoning": REASONING},
    }
    body: dict[str, Any] = {
        "id": "x",
        "model": "test-model",
        "choices": [choice] * choices,
    }
    if usage:
        body["usage"] = {
            "prompt_tokens": prompt,
            "completion_tokens": completion,
            "total_tokens": prompt + completion if total == "auto" else total,
            "completion_tokens_details": {"reasoning_tokens": 12},
        }
        if total == "omit":
            del body["usage"]["total_tokens"]
    return body


def ok(**kw: Any) -> httpx.Response:
    return httpx.Response(200, json=ok_body(**kw), headers={"x-request-id": "req_1"})


class Wire:
    """The fake network: a script of responses or exceptions, and a record of what was sent."""

    def __init__(self, *script: Any) -> None:
        self.script = list(script) or [ok()]
        self.requests: list[dict[str, Any]] = []

    def __call__(self, request: httpx.Request) -> httpx.Response:
        self.requests.append(json.loads(request.content))
        step = self.script.pop(0)
        if isinstance(step, Exception):
            raise step
        return step


class HttpFakeProvider:
    """Behaves like the Groq adapter: one HTTP call through the injected client, then classification."""

    def __init__(self, client: httpx.Client, settings: ChatSettings) -> None:
        self._client, self._settings = client, settings

    def generate(self, system_message: str, user_message: str) -> ProviderResult:
        try:
            response = self._client.post(
                "https://api.groq.com/openai/v1/chat/completions",
                json={
                    "model": self._settings.model,
                    "messages": [
                        {"role": "system", "content": system_message},
                        {"role": "user", "content": user_message},
                    ],
                    "temperature": 0.2,
                    "max_completion_tokens": MAX_COMPLETION_TOKENS,
                    "reasoning_effort": "low",
                    "stream": False,
                },
            )
        except httpx.ConnectError:
            return rejected(codes.PROVIDER_UNAVAILABLE)
        except httpx.TimeoutException:
            return uncertain(codes.PROVIDER_TIMEOUT)
        if response.status_code == 429:
            return rate_limited(1000)
        if response.status_code in (400, 401):
            return rejected(codes.PROVIDER_REJECTED)
        if response.status_code != 200:
            return uncertain(codes.PROVIDER_UNAVAILABLE)
        body = response.json()
        usage = normalize_usage(body.get("usage"))
        choices = body.get("choices")
        if (
            not isinstance(choices, list)
            or len(choices) != 1
            or choices[0].get("finish_reason") != "stop"
        ):
            return unusable(usage)
        return completed(choices[0]["message"]["content"], usage)


class Harness:
    """A complete, injectable CLI environment on documind_test."""

    def __init__(self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.setenv(
            "HF_HUB_OFFLINE", "0"
        )  # run_preflight forces it to 1; monkeypatch restores it
        self.repo_root = tmp_path / "repo"
        (self.repo_root / "uploads").mkdir(parents=True)
        (self.repo_root / ".env").write_text("# fake\n")
        self.out_dir = tmp_path / "evidence"
        self.out_dir.mkdir()
        self.s1_owner = make_user("s1@example.com")
        self.s3_owner = make_user("s3@example.com")
        self.document_id, self.chunk_ids = seed_documents(
            self.s1_owner,
            filename="guide.md",
            description="corpus:guide",
            text_len=50,
            chunks=3,
        )
        seed_documents(
            self.s1_owner,
            filename="other.md",
            description="corpus:other",
            text_len=10,
            chunks=0,
            embedding_id="some-other-model@" + "b" * 40,
        )  # not usable: another embedder
        seed_documents(
            self.s3_owner,
            filename="stale.md",
            description="corpus:stale",
            text_len=10,
            chunks=2,
            source_version=2,
        )  # not usable: stale source version
        head = rows("SELECT version_num FROM alembic_version")[0][0]
        self.contract = replace(
            DEFAULT_CONTRACT,
            database=engine.url.database,
            port=5434,
            migration_head=head,
            embedding_id=EMBEDDING_ID,
            s1_owner_id=self.s1_owner,
            s3_owner_id=self.s3_owner,
            s1_expected_usable_documents=1,
            s1_expected_usable_chunks=3,
            s1_document_id=self.document_id,
            s1_filename="guide.md",
            s1_description="corpus:guide",
            s1_extracted_chars=50,
        )
        self.runtime = cli.Runtime(
            engine=engine,
            database_url=f"postgresql://app_user:{DB_PASSWORD}@localhost:5434/{engine.url.database}",
            environment="development",
            environment_explicit=True,
            upload_dir="uploads",
            upload_root=(self.repo_root / "uploads").resolve(),
        )
        self.wire = Wire()
        self.embedder = FakeEmbedder()
        self.provider_factory_calls = 0
        self.session_calls = 0
        self._keys = 0
        self.deps = Deps(
            runtime_loader=lambda: self.runtime,
            settings_loader=lambda: SETTINGS,
            embedding_id_loader=lambda: EMBEDDING_ID,
            embedder_factory=lambda: self.embedder,
            session_factory=self._session,
            provider_factory=self._provider,
            transport_factory=lambda: httpx.MockTransport(self.wire),
            key_factory=self._key,
            clock=lambda: datetime.now(UTC),
            git_reader=lambda root: dict(GIT),
            code_hasher=lambda root: {"app/rag/chat_smoke_cli.py": "0" * 64},
        )

    def _session(self, runtime):
        self.session_calls += 1
        return Session(runtime.engine)

    def _provider(self, settings, client):
        self.provider_factory_calls += 1
        return HttpFakeProvider(client, settings)

    def _key(self, scenario: str) -> str:
        self._keys += 1
        return f"test-{scenario}-{self._keys}"

    def run(self, *flags: str, database: str | None = None, out_dir: str | None = None):
        import io

        out, err = io.StringIO(), io.StringIO()
        argv = [
            "--database",
            database or self.contract.database,
            "--out-dir",
            out_dir or str(self.out_dir),
            *flags,
        ]
        code = cli.main(
            argv,
            deps=self.deps,
            contract=self.contract,
            environ={},
            cwd=self.repo_root,
            repo_root=self.repo_root,
            stdout=out,
            stderr=err,
        )
        reports = sorted(self.out_dir.glob("*.json"))
        try:
            report = json.loads(reports[-1].read_text()) if reports else None
        except ValueError:
            report = None  # a deliberately foreign file
        return code, report, out.getvalue(), err.getvalue()


@pytest.fixture
def h(tmp_path, monkeypatch):
    return Harness(tmp_path, monkeypatch)


def chat_rows() -> dict[str, int]:
    return {
        t: rows(f"SELECT count(*) FROM {t}")[0][0]
        for t in (
            "chat_requests",
            "chat_request_attempts",
            "conversations",
            "messages",
            "message_citations",
        )
    }


def failed_checks(report, scenario: str) -> list[str]:
    return [
        c["name"]
        for c in report["scenarios"][scenario]["checks"]
        if c["required"] and not c["ok"]
    ]


# ------------------------------------------------------------------------------ attempt purpose


class _CountingDb:
    """Answers the one column query without a database."""

    def __init__(self, count: int) -> None:
        self.count, self.statements = count, []

    def execute(self, statement: Any) -> Any:
        self.statements.append(str(statement))
        return self

    def scalar_one(self) -> int:
        return self.count


class TestAttemptPurpose:
    def test_the_purpose_column_is_required(self):
        db = _CountingDb(0)
        check = cli.check_attempt_purpose_column(db)
        assert (check.name, check.ok, check.required) == (
            "attempt_purpose_column",
            False,
            True,
        )
        assert "incompatible schema" in check.detail
        (statement,) = db.statements
        assert "information_schema.columns" in statement
        assert "'chat_request_attempts'" in statement and "'purpose'" in statement

    def test_a_present_purpose_column_passes(self):
        check = cli.check_attempt_purpose_column(_CountingDb(1))
        assert check.ok and check.detail == ""

    def test_generation_attempts_pass(self):
        check = cli.check_attempt_purposes([{"purpose": "generation"}] * 2)
        assert (check.name, check.ok, check.required) == (
            "attempt_purpose_generation",
            True,
            True,
        )

    @pytest.mark.parametrize(
        "attempts",
        [
            [],
            [{}],
            [{"purpose": None}],
            [{"purpose": "rewrite"}],
            [{"purpose": "Generation"}],
            [{"purpose": "rewrite"}, {"purpose": "generation"}],
        ],
        ids=["none", "missing", "null", "rewrite", "wrong_case", "mixed"],
    )
    def test_anything_else_fails(self, attempts):
        assert not cli.check_attempt_purposes(attempts).ok


# ------------------------------------------------------------------------------ the contract


class TestContract:
    def test_the_approved_values_are_pinned(self):
        c = DEFAULT_CONTRACT
        assert cli.SCHEMA_VERSION == 2
        assert (c.database, c.port, c.migration_head) == (
            "documind_c97_smoke",
            5434,
            "d5b9e2a71c64",
        )
        assert (
            c.embedding_id
            == "intfloat/multilingual-e5-small@614241f622f53c4eeff9890bdc4f31cfecc418b3"
        )
        assert (c.s1_owner_id, c.s1_document_id, c.s3_owner_id) == (10, 56, 1)
        assert (c.s1_expected_usable_documents, c.s1_expected_usable_chunks) == (6, 176)
        assert c.s1_filename == "fastapi-deployment-docker-en.md"
        assert c.max_paid_calls == 1
        assert (
            c.question
            == APPROVED_QUESTION
            == (
                "In a Kubernetes deployment of a FastAPI application, where should replication be managed, and why "
                "does the guide recommend running a single Uvicorn process per application container instead of "
                "multiple workers?"
            )
        )
        assert c.database != "documind_db"
        assert (c.temperature, c.reasoning_effort, c.max_completion_tokens) == (
            0.2,
            "low",
            1024,
        )

    def test_there_is_no_s5_and_no_invalid_key_path(self):
        assert not hasattr(cli, "run_s5")


# ------------------------------------------------------------------------------ default mode


class TestPreflightOnly:
    def test_default_invocation_is_preflight_only_and_calls_no_provider(self, h):
        before = chat_rows()
        code, report, out, err = h.run()
        assert code == EXIT_OK, (out, err)
        assert report["mode"] == "preflight" and report["overall"] == "PREFLIGHT_PASSED"
        assert list(report["scenarios"]) == ["S0"]
        assert h.provider_factory_calls == 0 and h.wire.requests == []
        assert chat_rows() == before == {t: 0 for t in before}
        assert h.embedder.queries == 0

    def test_live_requires_the_explicit_flag_and_abbreviations_are_refused(self, h):
        h.run()
        assert h.provider_factory_calls == 0
        code, _, _, _ = h.run("--execute")  # argparse abbreviations are disabled
        assert code == 2
        assert h.provider_factory_calls == 0 and h.wire.requests == []

    def test_the_report_has_the_required_identity_fields(self, h):
        _, report, _, _ = h.run()
        assert report["git"] == GIT and report["code_sha256"]
        assert report["database"]["name"] == h.contract.database
        assert report["embedding"]["pinned_revision"] == "a" * 40
        assert report["owners"] == {"s1": h.s1_owner, "s3": h.s3_owner}
        assert report["question"] == APPROVED_QUESTION
        facts = report["scenarios"]["S0"]["facts"]
        assert facts["migration_revision"] == h.contract.migration_head
        assert (
            facts["s1_corpus"]["usable_chunks"] == 3
            and facts["s3_corpus"]["usable_documents"] == 0
        )


# ------------------------------------------------------------------------------ static refusals


class TestStaticRefusals:
    def refused(self, h, **changes):
        h.runtime = replace(h.runtime, **changes)
        code, report, _, err = h.run()
        assert code == EXIT_REFUSED, err
        assert report["overall"] == "REFUSED"
        assert (
            h.session_calls == 0 and h.provider_factory_calls == 0
        )  # nothing was contacted
        return report

    def url(self, h, host="localhost", port=5434, database=None):
        return f"postgresql://app_user:{DB_PASSWORD}@{host}:{port}/{database or h.contract.database}"

    def test_non_development_environment(self, h):
        self.refused(h, environment="production")

    def test_environment_not_explicit(self, h):
        self.refused(h, environment_explicit=False)

    @pytest.mark.parametrize(
        "host", ["db.example.com", "10.0.0.5", "127.0.0.2", "[::1]", "0.0.0.0"]
    )
    def test_non_loopback_or_unapproved_host(self, h, host):
        self.refused(h, database_url=self.url(h, host=host))

    @pytest.mark.parametrize("port", [5432, 5433, 5435, 6543])
    def test_wrong_port(self, h, port):
        self.refused(h, database_url=self.url(h, port=port))

    def test_production_database_in_the_url(self, h):
        self.refused(h, database_url=self.url(h, database="documind_db"))

    def test_production_database_as_the_argument(self, h):
        code, _report, _, _ = h.run(database="documind_db")
        assert code == EXIT_REFUSED and h.session_calls == 0

    def test_a_contract_naming_production_is_refused(self, h):
        h.contract = replace(h.contract, database="documind_db")
        h.runtime = replace(h.runtime, database_url=self.url(h, database="documind_db"))
        code, _, _, _ = h.run(database="documind_db")
        assert code == EXIT_REFUSED and h.session_calls == 0

    def test_database_argument_must_equal_the_contract(self, h):
        code, _, _, _ = h.run(database="some_other_db")
        assert code == EXIT_REFUSED and h.session_calls == 0

    def test_database_url_query_override_is_refused(self, h):
        self.refused(h, database_url=self.url(h) + "?host=otherhost")

    def test_unloadable_configuration_is_refused(self, h):
        def boom():
            raise RuntimeError("SECRET-CONFIG-DETAIL")

        h.deps.runtime_loader = boom
        code, report, out, err = h.run()
        assert code == EXIT_REFUSED or report["overall"] in {
            "REFUSED",
            "PREFLIGHT_FAILED",
        }
        assert "SECRET-CONFIG-DETAIL" not in json.dumps(report) + out + err
        assert h.session_calls == 0


# ------------------------------------------------------------------------------ gated preflight stages


class TestPreflightStages:
    def failed(self, report) -> str:
        assert report["overall"] in {"PREFLIGHT_FAILED", "REFUSED", "FAIL"}
        return report["scenarios"]["S0"]["failed_stage"]

    def test_actual_current_database_mismatch(self, h):
        # the URL names another database (static passes) but the engine really is documind_test
        h.contract = replace(h.contract, database="documind_elsewhere")
        h.runtime = replace(
            h.runtime,
            database_url=f"postgresql://u:{DB_PASSWORD}@localhost:5434/documind_elsewhere",
        )
        code, report, _, _ = h.run(database="documind_elsewhere")
        assert code == EXIT_FAILURE and self.failed(report) == "database"
        assert "current_database" in failed_checks(report, "S0")
        assert h.embedder.queries == 0 and h.provider_factory_calls == 0

    def test_migration_revision_mismatch(self, h):
        h.contract = replace(h.contract, migration_head="0" * 12)
        code, report, _, _ = h.run()
        assert code == EXIT_FAILURE and self.failed(report) == "database"
        assert "migration_head" in failed_checks(report, "S0")

    def test_missing_owner(self, h):
        h.contract = replace(h.contract, s1_owner_id=987_654)
        _, report, _, _ = h.run()
        assert "s1_owner_exists" in failed_checks(report, "S0")

    def test_s3_owner_missing(self, h):
        h.contract = replace(h.contract, s3_owner_id=987_654)
        _, report, _, _ = h.run()
        assert "s3_owner_exists" in failed_checks(report, "S0")

    def test_same_owner_for_both_scenarios(self, h):
        h.contract = replace(h.contract, s3_owner_id=h.s1_owner)
        _, report, _, _ = h.run()
        assert {"owners_differ"} <= set(failed_checks(report, "S0"))

    @pytest.mark.parametrize(
        "field,value",
        [("s1_expected_usable_documents", 2), ("s1_expected_usable_chunks", 4)],
    )
    def test_unexpected_s1_corpus(self, h, field, value):
        h.contract = replace(h.contract, **{field: value})
        _, report, _, _ = h.run()
        assert "s1_corpus_as_expected" in failed_checks(report, "S0")

    def test_s3_owner_with_a_usable_corpus_is_refused(self, h):
        seed_documents(
            h.s3_owner, filename="live.md", description="d", text_len=5, chunks=1
        )
        _, report, _, _ = h.run()
        assert "s3_owner_has_no_usable_corpus" in failed_checks(report, "S0")

    @pytest.mark.parametrize(
        "change",
        [
            {"s1_document_id": 987_654},
            {"s1_filename": "wrong.md"},
            {"s1_description": "wrong"},
            {"s1_extracted_chars": 51},
        ],
    )
    def test_s1_document_identity_mismatch(self, h, change):
        h.contract = replace(h.contract, **change)
        _, report, _, _ = h.run()
        assert "s1_document_identity" in failed_checks(report, "S0")

    def test_s1_document_owned_by_someone_else(self, h):
        other, _ = seed_documents(
            h.s3_owner,
            filename="guide.md",
            description="corpus:guide",
            text_len=50,
            chunks=0,
            source_version=2,
        )
        h.contract = replace(h.contract, s1_document_id=other)
        _, report, _, _ = h.run()
        assert "s1_document_identity" in failed_checks(report, "S0")

    def test_s1_document_not_currently_usable(self, h):
        execute(
            "UPDATE documents SET source_version = 2 WHERE id = :i", i=h.document_id
        )
        _, report, _, _ = h.run()
        failed = failed_checks(report, "S0")
        assert "s1_document_usable" in failed and "s1_corpus_as_expected" in failed

    def test_usability_follows_the_exact_embedding_id(self, h):
        execute(
            "UPDATE documents SET indexed_embedding_id = 'x@' || repeat('c', 40) WHERE id = :i",
            i=h.document_id,
        )
        _, report, _, _ = h.run()
        assert "s1_document_usable" in failed_checks(report, "S0")

    def test_embedding_id_mismatch_with_the_configuration(self, h):
        h.deps.embedding_id_loader = lambda: "other@" + "d" * 40
        code, report, _, _ = h.run()
        assert code == EXIT_FAILURE and self.failed(report) == "embedding_id"
        assert h.embedder.queries == 0

    def test_embedder_identity_mismatch_blocks(self, h):
        class Wrong(FakeEmbedder):
            embedding_id = "wrong@" + "e" * 40

        h.deps.embedder_factory = lambda: Wrong()
        _, report, _, _ = h.run("--execute-live")
        assert (
            self.failed(report) == "embedder"
            and h.provider_factory_calls == 0
            and h.wire.requests == []
        )

    def test_embedder_preflight_failure_blocks_execution(self, h):
        h.embedder.fail_signature = True
        code, report, out, err = h.run("--execute-live")
        assert code == EXIT_FAILURE and self.failed(report) == "embedder"
        detail = next(
            c
            for c in report["scenarios"]["S0"]["checks"]
            if c["name"] == "embedder_offline_preflight"
        )["detail"]
        assert (
            "OSError" in detail
            and "SECRET-EMBEDDER-DETAIL" not in json.dumps(report) + out + err
        )
        assert (
            h.provider_factory_calls == 0
            and h.wire.requests == []
            and chat_rows()["chat_requests"] == 0
        )

    def test_settings_failure_blocks_execution(self, h):
        from app.core.chat_config import ChatConfigError

        def bad():
            raise ChatConfigError("GROQ_API_KEY is required")

        h.deps.settings_loader = bad
        code, report, _, _ = h.run("--execute-live")
        assert code == EXIT_FAILURE and self.failed(report) == "chat_settings"
        assert h.session_calls == 0 and h.provider_factory_calls == 0

    @pytest.mark.parametrize("variable", ["LANGSMITH_TRACING", "LANGCHAIN_TRACING_V2"])
    def test_the_real_tracing_guard_blocks_execution(self, h, monkeypatch, variable):
        from app.core import chat_readiness

        chat_readiness.reset_chat_settings_cache()
        monkeypatch.setenv("GROQ_API_KEY", API_KEY)
        monkeypatch.setenv("CHAT_DAILY_TOKEN_LIMIT", "10000000")
        monkeypatch.setenv(variable, "true")
        h.deps.settings_loader = cli._default_settings_loader
        code, report, out, err = h.run("--execute-live")
        assert code == EXIT_FAILURE and self.failed(report) == "chat_settings"
        detail = next(
            c
            for c in report["scenarios"]["S0"]["checks"]
            if c["name"] == "chat_settings_and_tracing_guard"
        )
        assert detail["detail"] == "ChatTracingEnabledError"
        assert API_KEY not in json.dumps(report) + out + err
        assert h.session_calls == 0 and h.provider_factory_calls == 0
        chat_readiness.reset_chat_settings_cache()

    @pytest.mark.parametrize("question", ["", "   ", "a" * 2001, "abc\x00def"])
    def test_question_validation_failure_blocks_execution(self, h, question):
        h.contract = replace(h.contract, question=question)
        code, report, _, _ = h.run("--execute-live")
        assert code == EXIT_FAILURE and self.failed(report) == "question"
        assert h.session_calls == 0 and h.provider_factory_calls == 0

    def test_a_failed_preflight_never_starts_s1(self, h):
        h.contract = replace(h.contract, s1_expected_usable_chunks=99)
        code, report, _, _ = h.run("--execute-live")
        assert code == EXIT_FAILURE and list(report["scenarios"]) == ["S0"]
        assert h.provider_factory_calls == 0 and chat_rows()["chat_requests"] == 0


# ------------------------------------------------------------------------------ the output folder


class TestEvidenceOutput:
    def test_relative_folder_refused(self, h):
        code, _report, _, err = h.run(out_dir="evidence")
        assert code == EXIT_REFUSED and "absolute" in err and h.session_calls == 0

    def test_missing_folder_refused(self, h, tmp_path):
        code, _, _, err = h.run(out_dir=str(tmp_path / "nope"))
        assert (
            code == EXIT_REFUSED and "existing folder" in err and h.session_calls == 0
        )

    def test_a_file_is_not_a_folder(self, h, tmp_path):
        file = tmp_path / "f.json"
        file.write_text("x")
        code, _, _, _ = h.run(out_dir=str(file))
        assert code == EXIT_REFUSED

    @pytest.mark.parametrize(
        "sub", ["", "reports", "eval", "eval/dataset", "eval/dataset/draft"]
    )
    def test_folder_inside_the_repository_refused(self, h, sub):
        folder = h.repo_root / sub
        folder.mkdir(parents=True, exist_ok=True)
        code, _, _, err = h.run(out_dir=str(folder))
        assert (
            code == EXIT_REFUSED
            and "outside the repository" in err
            and h.session_calls == 0
        )
        assert list(folder.glob("c9_7_smoke_*")) == []

    def test_a_symlink_into_the_repository_is_refused(self, h, tmp_path):
        link = tmp_path / "link"
        try:
            link.symlink_to(h.repo_root, target_is_directory=True)
        except (OSError, NotImplementedError):
            pytest.skip("symlinks are not available")
        code, _, _, _ = h.run(out_dir=str(link))
        assert code == EXIT_REFUSED

    def test_an_existing_report_is_never_overwritten(self, h):
        fixed = datetime(2026, 11, 18, 5, 0, 0, tzinfo=UTC)
        h.deps.clock = lambda: fixed
        existing = h.out_dir / "c9_7_smoke_preflight_20261118T050000Z.json"
        existing.write_text("PRECIOUS")
        code, _, _, err = h.run()
        assert code == EXIT_REFUSED and "never overwritten" in err
        assert existing.read_text() == "PRECIOUS" and h.session_calls == 0

    def test_report_names_are_timestamped_and_distinct_by_mode(self, h):
        fixed = datetime(2026, 11, 18, 5, 0, 0, tzinfo=UTC)
        h.deps.clock = lambda: fixed
        h.run()
        h.run("--execute-live")
        assert sorted(p.name for p in h.out_dir.glob("*.json")) == [
            "c9_7_smoke_live_20261118T050000Z.json",
            "c9_7_smoke_preflight_20261118T050000Z.json",
        ]

    def test_the_report_file_exists_before_anything_is_read(self, h):
        seen = {}

        def probe():
            seen["files"] = sorted(p.name for p in h.out_dir.glob("*.json"))
            return h.runtime

        h.deps.runtime_loader = probe
        h.run()
        assert (
            len(seen["files"]) == 1
        )  # created exclusively before the application configuration was loaded

    def test_report_leak_guard(self):
        text = cli.serialize_report({"answer": f"the key is {API_KEY}"}, [API_KEY])
        assert API_KEY not in text

    def test_secrets_are_redacted_whatever_their_length(self):
        report = {"answer": "abc and Z and the key " + API_KEY, "note": {"k": "ab"}}
        text = cli.serialize_report(report, ["Z", "ab", API_KEY, ""])
        data = json.loads(text)
        assert data["credential_redactions"] >= 4
        for secret in ("Z", API_KEY):
            assert secret not in data["answer"]
        assert API_KEY not in text and "[REDACTED]" in text
        assert data["note"]["k"] == "[REDACTED]"

    def test_a_one_character_secret_is_redacted_and_the_json_stays_valid(self):
        data = json.loads(cli.serialize_report({"k": "banana", "b": 1}, ["a"]))
        assert data["k"] == "b[REDACTED]n[REDACTED]n[REDACTED]" and data["b"] == 1
        assert data["credential_redactions"] == 3

    def test_a_secret_in_a_key_or_with_json_special_characters_is_redacted(self):
        secret = 'p"w\\x'
        text = cli.serialize_report({secret: secret, "n": [secret]}, [secret])
        assert secret not in text and json.loads(text)["credential_redactions"] == 3

    def test_no_secret_means_zero_redactions(self):
        data = json.loads(
            cli.serialize_report({"answer": "fine"}, [API_KEY, "", "abc"])
        )
        assert data["credential_redactions"] == 0

    def test_the_final_scan_fails_closed(self, monkeypatch):
        monkeypatch.setattr(cli, "_redact_tree", lambda node, pattern: (node, 0))
        with pytest.raises(cli.ReportLeakError):
            cli.serialize_report({"answer": API_KEY}, [API_KEY])
        with pytest.raises(cli.ReportLeakError):
            cli.serialize_report({"answer": "ab"}, ["ab"])


# ------------------------------------------------------------------------------ S1-S4, live


class TestLiveSuccess:
    def test_exactly_one_provider_call_and_every_scenario_passes(self, h):
        code, report, out, err = h.run("--execute-live")
        assert code == EXIT_OK, (
            out,
            err,
            [(n, failed_checks(report, n)) for n in report["scenarios"]],
        )
        assert report["overall"] == "PASS"
        assert {n: s["status"] for n, s in report["scenarios"].items()} == {
            n: "PASS" for n in ("S0", "S1", "S2", "S3", "S4")
        }
        assert h.provider_factory_calls == 1 and len(h.wire.requests) == 1
        call = report["scenarios"]["S1"]["provider_call"]
        assert (
            call["calls_made"],
            call["calls_blocked"],
            call["http_requests_seen"],
            call["http_requests_blocked"],
        ) == (1, 0, 1, 0)
        assert_every_request_valid()

    def test_the_request_sent_has_the_documented_parameters_and_no_extra_content(
        self, h
    ):
        h.run("--execute-live")
        sent = h.wire.requests[0]
        assert {
            k: sent[k]
            for k in (
                "model",
                "temperature",
                "max_completion_tokens",
                "reasoning_effort",
                "stream",
            )
        } == {
            "model": "test-model",
            "temperature": 0.2,
            "max_completion_tokens": 1024,
            "reasoning_effort": "low",
            "stream": False,
        }

    def test_s1_evidence(self, h):
        _, report, _, _ = h.run("--execute-live")
        assert report["schema_version"] == 2
        s1 = report["scenarios"]["S1"]
        http = s1["provider_call"]["http"]
        assert (http["status_code"], http["choices_count"], http["finish_reason"]) == (
            200,
            1,
            "stop",
        )
        assert (
            http["prompt_tokens"],
            http["completion_tokens"],
            http["total_tokens"],
            http["reasoning_tokens"],
        ) == (700, 60, 760, 12)
        assert (
            http["sent_parameters"]["reasoning_effort"] == "low"
            and http["latency_ms"] is not None
        )
        assert s1["provider_call"]["provider_latency_ms"] is not None
        attempt = s1["evidence"]["attempts"][0]
        assert (
            attempt["status"],
            attempt["prompt_tokens"],
            attempt["completion_tokens"],
            attempt["charged_tokens"],
        ) == ("succeeded", 700, 60, 760)
        assert attempt["purpose"] == "generation"
        assert s1["evidence"]["answer"] == ANSWER
        assert [
            (c["ordinal"], c["marker"], c["chunk_id"])
            for c in s1["evidence"]["citations"]
        ] == [(1, 1, h.chunk_ids[0]), (2, 2, h.chunk_ids[1])]
        assert s1["idempotency_key"] == "test-s1-1"
        assert s1["provider_parameters"]["http_request_succeeded"] is True
        assert s1["provider_parameters"]["silent_acceptance_proven"] is False
        assert "accepted_by_provider" not in s1["provider_parameters"]
        assert s1["provider_parameters"]["changed_by_this_run"] is False
        assert s1["reasoning_content"] == {
            "read": False,
            "stored": False,
            "basis": s1["reasoning_content"]["basis"],
        }
        ledger = s1["ledger"]
        assert ledger["settled_tokens"] - ledger["baseline_settled_tokens"] == 760

    def test_the_estimator_comparison_is_reported_and_nothing_is_changed(self, h):
        _, report, _, _ = h.run("--execute-live")
        est = report["scenarios"]["S1"]["estimator_calibration"]
        assert est["available"] and est["actual_prompt_tokens"] == 700
        assert (
            est["reserved_tokens"]
            == est["estimated_prompt_tokens"] + MAX_COMPLETION_TOKENS
        )
        assert est["estimate_minus_actual"] == est["estimated_prompt_tokens"] - 700
        assert est["unused_reservation_tokens"] == est["reserved_tokens"] - 760
        assert est["reasoning_tokens_reported"] == 12 and "not changed" in est["note"]

    def test_s2_replay_makes_no_extra_call_attempt_or_charge(self, h):
        _, report, _, _ = h.run("--execute-live")
        assert report["scenarios"]["S2"]["status"] == "PASS"
        assert len(h.wire.requests) == 1
        attempts = rows(
            "SELECT count(*), sum(charged_tokens) FROM chat_request_attempts WHERE request_id IN"
            " (SELECT id FROM chat_requests WHERE owner_id = :o)",
            o=h.s1_owner,
        )[0]
        assert tuple(attempts) == (1, 760)

    def test_s3_no_context_has_no_attempt_reservation_or_call(self, h):
        _, report, _, _ = h.run("--execute-live")
        assert report["scenarios"]["S3"]["status"] == "PASS"
        request = rows(
            "SELECT status, error_code FROM chat_requests WHERE owner_id = :o",
            o=h.s3_owner,
        )
        assert [tuple(r) for r in request] == [("failed", codes.NO_CONTEXT)]
        assert (
            rows(
                "SELECT count(*) FROM chat_request_attempts a JOIN chat_requests r ON r.id = a.request_id"
                " WHERE r.owner_id = :o",
                o=h.s3_owner,
            )[0][0]
            == 0
        )
        assert len(h.wire.requests) == 1

    def test_s4_invalid_questions_never_reach_registration(self, h):
        _, report, _, _ = h.run("--execute-live")
        s4 = report["scenarios"]["S4"]
        assert s4["status"] == "PASS"
        assert [c["name"] for c in s4["checks"]][:3] == [
            "blank_refused_before_registration",
            "too_long_2001_refused_before_registration",
            "contains_nul_refused_before_registration",
        ]
        assert rows("SELECT count(*) FROM chat_requests")[0][0] == 2  # S1 and S3 only

    def test_s4_detects_a_question_that_was_not_refused(self, h, monkeypatch):
        monkeypatch.setattr(
            cli, "validate_question", lambda question: question
        )  # a broken validator
        _, report, _, _ = h.run("--execute-live")
        assert report["scenarios"]["S4"]["status"] == "FAIL"
        assert "no_request_attempt_or_reservation_created" in failed_checks(
            report, "S4"
        )

    def test_the_report_and_output_contain_no_secrets_or_reasoning(self, h):
        _code, _report, out, err = h.run("--execute-live")
        text = (next(h.out_dir.glob("*.json"))).read_text()
        for needle in (
            API_KEY,
            DB_PASSWORD,
            REASONING,
            "postgresql://",
            "app_user",
            'reasoning":',
        ):
            assert needle not in text + out + err, needle
        assert "chunk number" not in text  # no source text, no extracted text

    def test_a_secret_in_the_answer_is_redacted_not_written(self, h):
        h.wire.script = [ok(content=f"[1] the key is {API_KEY}")]
        _code, _report, out, err = h.run("--execute-live")
        text = next(h.out_dir.glob("*.json")).read_text()
        assert API_KEY not in text + out + err
        data = json.loads(text)
        assert data["credential_redactions"] >= 1 and "[REDACTED]" in text
        assert data["overall"] != "REPORT_BLOCKED"


# ------------------------------------------------------------------------------ S1 failure handling


class TestProviderOutcomes:
    def live(self, h, *script):
        h.wire.script = list(script)
        return h.run("--execute-live")

    def only_one_http_call(self, h):
        assert len(h.wire.requests) == 1

    @pytest.mark.parametrize(
        "step",
        [
            httpx.Response(500, json={"error": "x"}),
            httpx.Response(503, json={}),
            httpx.ReadTimeout("secret detail"),
            httpx.ReadError("secret detail"),
        ],
    )
    def test_an_ambiguous_provider_result_is_uncertain_and_never_retried(self, h, step):
        code, report, out, err = self.live(h, step)
        assert code == EXIT_UNCERTAIN and report["overall"] == "UNCERTAIN"
        assert report["scenarios"]["S1"]["status"] == "UNCERTAIN"
        assert {n: report["scenarios"][n]["status"] for n in ("S2", "S3", "S4")} == {
            n: "SKIPPED" for n in ("S2", "S3", "S4")
        }
        self.only_one_http_call(h)
        assert h.provider_factory_calls == 1
        attempt = rows(
            "SELECT status, charged_tokens, reserved_tokens FROM chat_request_attempts"
        )
        assert (
            len(attempt) == 1
            and attempt[0].status == "uncertain"
            and attempt[0].charged_tokens == attempt[0].reserved_tokens
        )
        assert "secret detail" not in json.dumps(report) + out + err
        assert_every_request_valid()

    def test_a_provider_that_raises_is_uncertain(self, h):
        class Boom:
            def generate(self, system, user):
                raise RuntimeError("SECRET-PROVIDER-DETAIL")

        h.deps.provider_factory = lambda settings, client: Boom()
        code, report, out, err = h.run("--execute-live")
        assert (
            code == EXIT_UNCERTAIN
            and report["scenarios"]["S1"]["provider_call"]["raised_class"]
            == "RuntimeError"
        )
        assert "SECRET-PROVIDER-DETAIL" not in json.dumps(report) + out + err
        assert rows("SELECT count(*) FROM chat_request_attempts")[0][0] == 1

    def test_a_429_is_not_retried(self, h):
        code, report, _, _ = self.live(
            h, httpx.Response(429, headers={"retry-after": "1"}, json={}), ok()
        )
        self.only_one_http_call(h)  # the queued second response was never fetched
        s1 = report["scenarios"]["S1"]
        assert (
            code == EXIT_FAILURE
            and s1["status"] == "FAIL"
            and s1["retry_suppressed"] is True
        )
        assert (
            rows("SELECT status, charged_tokens FROM chat_request_attempts")[0].status
            == "rate_limited"
        )
        assert report["scenarios"]["S2"]["status"] == "SKIPPED"

    def test_a_rejection_is_a_failure_not_uncertain_and_costs_nothing(self, h):
        code, report, _, _ = self.live(h, httpx.Response(401, json={}))
        assert code == EXIT_FAILURE and report["scenarios"]["S1"]["status"] == "FAIL"
        attempt = rows("SELECT status, charged_tokens FROM chat_request_attempts")[0]
        assert (attempt.status, attempt.charged_tokens) == ("rejected", 0)
        self.only_one_http_call(h)

    def test_the_transport_cap_blocks_a_second_request_even_if_the_pipeline_asked(
        self, h
    ):
        # a provider that (wrongly) tries twice: the second HTTP request never reaches the wire
        class Twice(HttpFakeProvider):
            def generate(self, system, user):
                first = super().generate(system, user)
                super().generate(system, user)
                return first

        h.deps.provider_factory = lambda settings, client: Twice(client, settings)
        code, report, _, _ = h.run("--execute-live")
        assert len(h.wire.requests) == 1
        s1 = report["scenarios"]["S1"]
        assert s1["provider_call"]["http_requests_blocked"] == 1
        # a blocked retry means the first request may have been billed: UNCERTAIN, never a pass
        assert s1["status"] == "UNCERTAIN" and code == EXIT_UNCERTAIN

    @pytest.mark.parametrize(
        "response,expected",
        [
            (ok(choices=2), "exactly_one_choice"),
            (ok(finish="length"), "finish_reason_stop"),
        ],
    )
    def test_invalid_choice_count_or_finish_reason_fails_s1(
        self, h, response, expected
    ):
        code, report, _, _ = self.live(h, response)
        s1 = report["scenarios"]["S1"]
        assert code == EXIT_FAILURE and s1["status"] == "FAIL"
        http = s1["provider_call"]["http"]
        assert (http["choices_count"], http["finish_reason"]) in {
            (2, None),
            (1, "length"),
        }
        assert (
            rows("SELECT status FROM chat_request_attempts")[0].status
            == "failed_with_usage"
        )
        assert rows("SELECT count(*) FROM messages")[0][0] == 0
        assert report["scenarios"]["S2"]["status"] == "SKIPPED"
        assert (
            report["scenarios"]["S3"]["status"] == "PASS"
            and report["scenarios"]["S4"]["status"] == "PASS"
        )

    def test_missing_usage_fails_the_billing_checks(self, h):
        code, report, _, _ = self.live(h, ok(usage=False))
        assert code == EXIT_FAILURE
        failed = failed_checks(report, "S1")
        assert {
            "provider_result_completed_with_usage",
            "http_usage_present",
            "charge_equals_usage_total",
        } <= set(failed)

    def test_a_non_stop_finish_with_usage_is_never_published(self, h):
        self.live(h, ok(finish="length"))
        assert rows("SELECT count(*) FROM messages")[0][0] == 0

    def test_a_report_is_written_even_when_the_pipeline_crashes_after_the_call(
        self, h, monkeypatch
    ):
        def crash(*args, **kwargs):
            raise RuntimeError("SECRET-CRASH-DETAIL")

        monkeypatch.setattr(cli, "request_evidence", crash)
        code, report, out, err = h.run("--execute-live")
        assert code == EXIT_UNCERTAIN and report["overall"] == "UNCERTAIN"
        assert (
            len(h.wire.requests) == 1
            and "SECRET-CRASH-DETAIL" not in json.dumps(report) + out + err
        )


# ------------------------------------------------------------------------------ invariants are enforced


class TestInvariantsAreEnforced:
    """verify_s1 must FAIL when the database or the provider disagree: each case corrupts one fact."""

    @pytest.fixture
    def done(self, h):
        pre = cli.run_preflight_stage(
            h.contract,
            h.contract.database,
            h.deps,
            environ={},
            cwd=h.repo_root,
            repo_root=h.repo_root,
        )
        assert pre.ok
        scenario, handles = cli.run_s1(h.deps, h.runtime, h.contract, pre)
        assert scenario.status == "PASS", [
            (c.name, c.detail) for c in scenario.checks if not c.ok
        ]
        return h, pre, handles

    def verify(self, done, evidence_change=None):
        h, pre, handles = done
        evidence = cli.request_evidence(h.deps, h.runtime, handles["request_id"])
        if evidence_change:
            evidence_change(evidence)
        submission = Submission(
            RegistrationResult(RegistrationOutcome.CREATED, handles["request_id"]),
            PipelineResult(PipelineOutcome.ANSWERED),
        )
        base = (datetime.now(UTC).date(), 0, 0)
        checks, _ = cli.verify_s1(
            h.deps,
            h.runtime,
            h.contract,
            submission=submission,
            evidence=evidence,
            recorder=handles["recorder"],
            transport=handles["transport"],
            embedder=pre.embedder,
            baseline=base,
            settings=SETTINGS,
        )
        return {c.name for c in checks if c.required and not c.ok}

    def test_the_untouched_run_verifies_cleanly(self, done):
        assert self.verify(done) == set()

    def test_charge_not_equal_to_usage(self, done):
        assert "charge_equals_usage_total" in self.verify(
            done, lambda e: e["attempts"][0].update(charged_tokens=761)
        )

    def test_charge_not_equal_to_usage_in_the_database(self, done):
        execute(
            "UPDATE chat_request_attempts SET charged_tokens = charged_tokens + 5, prompt_tokens = prompt_tokens + 5"
        )
        assert {
            "charge_equals_usage_total",
            "attempt_tokens_equal_provider_usage",
        } <= self.verify(done)

    def test_ledger_disagrees_with_persisted_usage(self, done):
        # the ledger delta no longer equals the charge when the baseline is wrong
        h, pre, handles = done
        evidence = cli.request_evidence(h.deps, h.runtime, handles["request_id"])
        submission = Submission(
            RegistrationResult(RegistrationOutcome.CREATED, handles["request_id"]),
            PipelineResult(PipelineOutcome.ANSWERED),
        )
        checks, _ = cli.verify_s1(
            h.deps,
            h.runtime,
            h.contract,
            submission=submission,
            evidence=evidence,
            recorder=handles["recorder"],
            transport=handles["transport"],
            embedder=pre.embedder,
            baseline=(datetime.now(UTC).date(), 100, 0),
            settings=SETTINGS,
        )
        assert "ledger_delta_equals_charge" in {c.name for c in checks if not c.ok}

    def test_wrong_message_pair(self, done):
        assert "message_pair_consistent" in self.verify(
            done, lambda e: e["messages"].pop()
        )
        assert "message_pair_consistent" in self.verify(
            done, lambda e: e["messages"][0].update(content="other")
        )
        assert "message_pair_consistent" in self.verify(
            done, lambda e: e["messages"][1].update(role="user")
        )

    def test_wrong_conversation_owner(self, done):
        assert "message_pair_consistent" in self.verify(
            done, lambda e: e.update(conversation_owner_id=999)
        )

    def test_a_second_attempt(self, done):
        assert "single_attempt_succeeded" in self.verify(
            done, lambda e: e["attempts"].append(dict(e["attempts"][0]))
        )

    def test_attempt_not_succeeded(self, done):
        assert "single_attempt_succeeded" in self.verify(
            done, lambda e: e["attempts"][0].update(status="uncertain")
        )

    @pytest.mark.parametrize(
        "change",
        [
            lambda e: e["attempts"][0].update(purpose="rewrite"),
            lambda e: e["attempts"][0].pop("purpose"),
        ],
        ids=["rewrite", "missing"],
    )
    def test_an_attempt_that_is_not_generation(self, done, change):
        assert self.verify(done, change) == {"attempt_purpose_generation"}

    def test_a_stored_rewrite_attempt_fails_s1(self, done):
        execute("UPDATE chat_request_attempts SET purpose = 'rewrite'")
        assert "attempt_purpose_generation" in self.verify(done)

    @pytest.mark.parametrize(
        "change",
        [
            {"chunk_id": 987_654},
            {"document_id": 99},
            {"start_offset": 1},
            {"span_sha256": "f" * 64},
            {"source_sha256": "e" * 64},
            {"marker": 3},
        ],
    )
    def test_a_citation_row_that_does_not_match_the_retrieved_chunk(self, done, change):
        assert "citation_rows_match_retrieved_chunks" in self.verify(
            done, lambda e: e["citations"][0].update(change)
        )

    def test_citation_ordinals_must_be_contiguous(self, done):
        assert "citation_rows_match_retrieved_chunks" in self.verify(
            done, lambda e: e["citations"][1].update(ordinal=3)
        )

    def test_markers_must_resolve_against_the_stored_answer(self, done):
        assert "citation_markers_resolve" in self.verify(
            done, lambda e: e["citations"].pop()
        )
        assert "citation_markers_resolve" in self.verify(
            done,
            lambda e: e["messages"][1].update(
                content="Cites [9] which does not exist."
            ),
        )

    def test_a_different_reservation_means_a_different_retrieval(self, done):
        assert "reservation_reproduced" in self.verify(
            done, lambda e: e["attempts"][0].update(reserved_tokens=5000)
        )

    def test_citations_are_an_observation_not_a_requirement_when_absent(self, h):
        h.wire.script = [ok(content="No markers here.")]
        code, report, _, _ = h.run("--execute-live")
        checks = {c["name"]: c for c in report["scenarios"]["S1"]["checks"]}
        assert (
            checks["answer_has_citations"]["ok"] is False
            and checks["answer_has_citations"]["required"] is False
        )
        assert report["scenarios"]["S1"]["status"] == "PASS" and code == EXIT_OK

    def test_invalid_markers_in_the_answer_are_observed_not_failed(self, h):
        h.wire.script = [ok(content="[1] The key is stored, see Section [12].")]
        code, report, _, _ = h.run("--execute-live")
        checks = {c["name"]: c for c in report["scenarios"]["S1"]["checks"]}
        assert checks["citation_markers_resolve"]["ok"] is True
        assert checks["answer_invalid_markers"]["ok"] is False
        assert checks["answer_invalid_markers"]["required"] is False
        assert report["scenarios"]["S1"]["status"] == "PASS" and code == EXIT_OK

    def test_s2_detects_new_rows(self, done, monkeypatch):
        h, pre, handles = done
        original = cli.submit_question

        def sneaky(*args, **kwargs):
            execute(
                "INSERT INTO chat_requests (owner_id, idempotency_key, request_sha256, status, creates_conversation)"
                " VALUES (:o, 'extra', :h, 'in_progress', true)",
                o=h.s1_owner,
                h="a" * 64,
            )
            return original(*args, **kwargs)

        monkeypatch.setattr(cli, "submit_question", sneaky)
        assert cli.run_s2(h.deps, h.runtime, h.contract, pre, handles).status == "FAIL"

    def test_s3_detects_a_corpus_that_is_not_empty(self, done):
        h, pre, _handles = done
        seed_documents(
            h.s3_owner, filename="live.md", description="d", text_len=5, chunks=1
        )
        scenario = cli.run_s3(h.deps, h.runtime, h.contract, pre)
        assert (
            scenario.status == "FAIL"
        )  # the forbidden provider was reached, so it cannot pass
        assert any(
            c.name == "no_provider_call" or c.name == "pipeline_failed_with_no_context"
            for c in scenario.checks
            if not c.ok
        )


# ------------------------------------------------------------------------------ the capture module


class TestCapture:
    def transport(self, response=None, max_requests=1):
        from app.rag.chat_smoke_capture import CapturingTransport

        wire = Wire(*([response] if response is not None else [ok(), ok()]))
        return CapturingTransport(
            httpx.MockTransport(wire), max_requests=max_requests
        ), wire

    def post(self, transport):
        with httpx.Client(transport=transport) as client:
            return client.post(
                "https://example.test/x",
                json={
                    "model": "m",
                    "temperature": 0.2,
                    "stream": False,
                    "messages": [{"role": "user", "content": "PRIVATE-PROMPT"}],
                },
            )

    def test_one_request_passes_and_is_captured_without_content(self):
        transport, _wire = self.transport()
        assert self.post(transport).status_code == 200
        capture = transport.capture.as_dict()
        assert capture["sent_parameters"] == {
            "model": "m",
            "temperature": 0.2,
            "stream": False,
        }
        assert capture["message_roles"] == ["user"] and capture["choices_count"] == 1
        assert "PRIVATE-PROMPT" not in json.dumps(
            capture
        ) and REASONING not in json.dumps(capture)
        assert capture["reasoning_tokens"] == 12 and capture["response_headers"] == {
            "x-request-id": "req_1"
        }

    def test_the_body_can_still_be_read_after_capture(self):
        transport, _ = self.transport()
        assert self.post(transport).json()["choices"][0]["message"]["content"] == ANSWER

    def test_a_second_request_is_blocked_before_it_is_sent(self):
        transport, wire = self.transport()
        self.post(transport)
        with pytest.raises(httpx.ReadError) as info:
            self.post(transport)
        assert not isinstance(info.value, httpx.ConnectError)  # never "never sent"
        assert (
            len(wire.requests) == 1
            and transport.requests_blocked == 1
            and transport.requests_seen == 2
        )

    def test_a_transport_error_is_recorded_by_class_name_only(self):
        transport, _ = self.transport(httpx.ReadTimeout("SECRET"))
        with pytest.raises(httpx.ReadTimeout):
            self.post(transport)
        assert (
            transport.capture.transport_error_class == "ReadTimeout"
            and "SECRET" not in json.dumps(transport.capture.as_dict())
        )

    @pytest.mark.parametrize(
        "body",
        [
            b"not json",
            b"[1, 2]",
            b'{"choices": "x", "usage": []}',
            b'{"usage": {"prompt_tokens": true}}',
        ],
    )
    def test_malformed_bodies_are_tolerated(self, body):
        transport, _ = self.transport(httpx.Response(200, content=body))
        assert self.post(transport).status_code == 200
        assert transport.capture.prompt_tokens is None

    def test_bool_and_negative_usage_are_ignored(self):
        transport, _ = self.transport(
            httpx.Response(
                200,
                json={
                    "choices": [],
                    "usage": {
                        "prompt_tokens": True,
                        "completion_tokens": -1,
                        "total_tokens": 5,
                    },
                },
            )
        )
        self.post(transport)
        assert (
            transport.capture.prompt_tokens,
            transport.capture.completion_tokens,
            transport.capture.total_tokens,
        ) == (None, None, 5)

    def test_invalid_cap_values(self):
        from app.rag.chat_smoke_capture import CapturingTransport, RecordingProvider

        for bad in (0, -1, True and "1"):
            with pytest.raises(ValueError):
                CapturingTransport(httpx.MockTransport(Wire()), max_requests=bad)
        with pytest.raises(ValueError):
            RecordingProvider(object(), max_calls=-1)

    def test_recording_provider_allows_one_call_then_rejects_without_calling(self):
        from app.rag.chat_smoke_capture import RecordingProvider

        calls = []

        class Inner:
            def generate(self, s, u):
                calls.append(1)
                return completed("x", None)

        recorder = RecordingProvider(Inner(), max_calls=1)
        assert recorder.generate("s", "u").kind.value == "completed"
        blocked = recorder.generate("s", "u")
        assert (
            blocked.kind.value == "uncertain"  # never a zero-charge rejection
            and blocked.error_code == codes.PROVIDER_UNAVAILABLE
        )
        assert len(calls) == 1 and (recorder.calls_made, recorder.calls_blocked) == (
            1,
            1,
        )

    def test_forbidden_provider_raises_and_counts(self):
        from app.rag.chat_smoke_capture import (
            ForbiddenProvider,
            ProviderCallForbiddenError,
        )

        forbidden = ForbiddenProvider()
        with pytest.raises(ProviderCallForbiddenError):
            forbidden.generate("s", "u")
        assert forbidden.calls == 1


# ------------------------------------------------------------------------------ HTTP usage totals


class TestHttpUsageTotals:
    @pytest.mark.parametrize(
        "kw,expected",
        [
            ({"total": "omit"}, "http_total_tokens_present"),
            ({"total": 999}, "http_total_equals_prompt_plus_completion"),
            ({"total": 761}, "http_total_equals_prompt_plus_completion"),
        ],
    )
    def test_a_missing_or_inconsistent_total_fails_s1(self, h, kw, expected):
        h.wire.script = [ok(**kw)]
        code, report, _, _ = h.run("--execute-live")
        assert code == EXIT_FAILURE and report["scenarios"]["S1"]["status"] == "FAIL"
        assert expected in failed_checks(report, "S1")
        assert len(h.wire.requests) == 1

    def test_a_consistent_total_passes_every_total_check(self, h):
        _, report, _, _ = h.run("--execute-live")
        names = {c["name"]: c["ok"] for c in report["scenarios"]["S1"]["checks"]}
        for name in (
            "http_total_tokens_present",
            "http_total_equals_prompt_plus_completion",
            "http_usage_equals_provider_usage",
        ):
            assert names[name] is True, name

    def test_the_http_vs_provider_check_is_unconditional(self, h):
        _, report, _, _ = h.run("--execute-live")
        names = [c["name"] for c in report["scenarios"]["S1"]["checks"]]
        assert "http_usage_equals_provider_usage" in names


# ------------------------------------------------------------------------------ the REAL adapter


groq = pytest.importorskip("groq")


class CountingWire:
    """A mock HTTP transport script that counts every request that reaches it."""

    def __init__(self, *script: Any) -> None:
        self.script = list(script)
        self.count = 0

    def __call__(self, request: httpx.Request) -> httpx.Response:
        self.count += 1
        step = self.script.pop(0)
        if isinstance(step, Exception):
            raise step
        return step


def real_provider(wire: Any, *, cap: int = 1):
    from app.rag.chat_provider_groq import GroqChatProvider
    from app.rag.chat_smoke_capture import CapturingTransport

    transport = CapturingTransport(httpx.MockTransport(wire), max_requests=cap)
    client = httpx.Client(transport=transport)
    return GroqChatProvider(SETTINGS, http_client=client), transport


class TestRealAdapter:
    """The real GroqChatProvider and the real SDK over a mock HTTP transport."""

    def test_default_sdk_retries_are_off(self):
        provider, _ = real_provider(CountingWire())
        assert provider._client.max_retries == 0

    def test_success_sends_the_documented_parameters(self):
        wire = CountingWire(ok())
        provider, transport = real_provider(wire)
        result = provider.generate("system text", "user text")
        assert result.kind.value == "completed" and result.usage is not None
        assert (result.usage.prompt_tokens, result.usage.completion_tokens) == (700, 60)
        assert wire.count == 1 and transport.requests_blocked == 0
        assert transport.capture.sent_parameters == {
            "model": "test-model",
            "temperature": 0.2,
            "max_completion_tokens": MAX_COMPLETION_TOKENS,
            "reasoning_effort": "low",
            "stream": False,
        }

    @pytest.mark.parametrize(
        "step,kind,code",
        [
            (
                httpx.Response(500, json={"error": {}}),
                "uncertain",
                codes.PROVIDER_UNAVAILABLE,
            ),
            (httpx.Response(503, json={}), "uncertain", codes.PROVIDER_UNAVAILABLE),
            (httpx.Response(408, json={}), "uncertain", codes.PROVIDER_UNAVAILABLE),
            (httpx.Response(401, json={}), "rejected", codes.PROVIDER_REJECTED),
            (
                httpx.Response(429, json={}, headers={"retry-after": "2"}),
                "rate_limited",
                None,
            ),
            (httpx.ReadTimeout("x"), "uncertain", codes.PROVIDER_TIMEOUT),
            (httpx.ReadError("x"), "uncertain", codes.PROVIDER_UNAVAILABLE),
        ],
    )
    def test_each_failure_makes_exactly_one_http_request(self, step, kind, code):
        # status codes the SDK retries by default (408, 429, 5xx) and timeouts: one request only
        wire = CountingWire(step, httpx.Response(200, json=ok_body()))
        provider, _ = real_provider(wire, cap=5)
        result = provider.generate("s", "u")
        assert wire.count == 1, "the SDK retried"
        assert result.kind.value == kind
        if code is not None:
            assert result.error_code == code

    def test_a_429_keeps_its_retry_after(self):
        wire = CountingWire(
            httpx.Response(429, json={}, headers={"retry-after": "2"}), ok()
        )
        provider, _ = real_provider(wire, cap=5)
        result = provider.generate("s", "u")
        assert result.kind.value == "rate_limited" and result.retry_after_ms == 2000

    def test_a_connect_error_is_a_zero_charge_rejection(self):
        wire = CountingWire(httpx.ConnectError("x"))
        provider, _ = real_provider(wire)
        result = provider.generate("s", "u")
        assert (result.kind.value, result.error_code) == (
            "rejected",
            codes.PROVIDER_UNAVAILABLE,
        )
        assert wire.count == 1

    def test_sdk_retries_turned_on_cannot_become_a_zero_charge_rejection(
        self, monkeypatch
    ):
        # simulate the hazard: an SDK client that retries. The first request (a 500) is ambiguous;
        # the retry is blocked by the transport cap and must NOT read as "never sent"
        monkeypatch.setattr("time.sleep", lambda *_: None)
        wire = CountingWire(httpx.Response(500, json={}), ok())
        provider, transport = real_provider(wire)
        provider._client = provider._client.with_options(max_retries=2)
        result = provider.generate("s", "u")
        assert wire.count == 1 and transport.requests_blocked >= 1
        assert result.kind.value == "uncertain"

    def test_default_provider_factory_asserts_max_retries_zero(self, monkeypatch):
        import app.rag.chat_provider_groq as adapter

        class Retrying:
            closed = False

            def __init__(self, settings, *, http_client=None):
                self._client = type("C", (), {"max_retries": 2})()

            def close(self):
                Retrying.closed = True

        monkeypatch.setattr(adapter, "GroqChatProvider", Retrying)
        with pytest.raises(cli.SmokeRefusedError):
            cli._default_provider(SETTINGS, httpx.Client())
        assert Retrying.closed

    def test_default_provider_factory_accepts_the_real_adapter(self):
        provider = cli._default_provider(
            SETTINGS, httpx.Client(transport=httpx.MockTransport(CountingWire()))
        )
        assert provider._client.max_retries == 0


class TestRealAdapterThroughTheCli:
    def test_a_full_live_run_with_the_real_adapter_passes(self, h):
        h.deps.provider_factory = cli._default_provider
        h.wire.script = [ok()]
        code, report, _, _ = h.run("--execute-live")
        assert code == EXIT_OK, report["scenarios"]["S1"]["checks"]
        assert len(h.wire.requests) == 1
        s1 = report["scenarios"]["S1"]
        assert s1["provider_parameters"]["http_request_succeeded"] is True

    @pytest.mark.parametrize(
        "step",
        [httpx.Response(500, json={}), httpx.ReadTimeout("x"), httpx.ReadError("x")],
    )
    def test_an_ambiguous_failure_is_uncertain_with_one_request(self, h, step):
        h.deps.provider_factory = cli._default_provider
        h.wire.script = [step, ok()]
        code, report, _, _ = h.run("--execute-live")
        assert code == EXIT_UNCERTAIN and report["overall"] == "UNCERTAIN"
        assert len(h.wire.requests) == 1
        attempt = rows("SELECT status, charged_tokens FROM chat_request_attempts")[0]
        assert attempt.status == "uncertain"

    def test_sdk_retries_on_end_in_uncertain_not_a_zero_charge_rejection(
        self, h, monkeypatch
    ):
        monkeypatch.setattr("time.sleep", lambda *_: None)

        def retrying(settings, client):
            provider = cli._default_provider(settings, client)
            provider._client = provider._client.with_options(max_retries=2)
            return provider

        h.deps.provider_factory = retrying
        h.wire.script = [httpx.Response(500, json={}), ok()]
        code, report, _, _ = h.run("--execute-live")
        s1 = report["scenarios"]["S1"]
        assert code == EXIT_UNCERTAIN and s1["status"] == "UNCERTAIN"
        assert len(h.wire.requests) == 1
        assert s1["provider_call"]["http_requests_blocked"] >= 1
        attempt = rows("SELECT status FROM chat_request_attempts")[0]
        assert attempt.status != "rejected"

    def test_a_client_with_sdk_retries_is_refused_before_anything_is_registered(
        self, h, monkeypatch
    ):
        import app.rag.chat_provider_groq as adapter

        class Retrying:
            def __init__(self, settings, *, http_client=None):
                self._client = type("C", (), {"max_retries": 2})()

            def close(self):
                pass

        monkeypatch.setattr(adapter, "GroqChatProvider", Retrying)
        h.deps.provider_factory = cli._default_provider
        code, report, _, _ = h.run("--execute-live")
        assert code != EXIT_OK and h.wire.requests == []
        assert report["scenarios"]["S1"]["status"] != "PASS"
        assert chat_rows()["chat_requests"] == 0
