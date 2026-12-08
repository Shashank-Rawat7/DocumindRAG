"""C9.7 live Groq smoke test: command line and orchestration (Component 12 / C9.7).

    venv\\Scripts\\python.exe scripts\\c97_chat_smoke.py --database documind_c97_smoke ^
        --out-dir D:\\DocuMindBackups\\c9_7_smoke                 (preflight only: no provider call)
    ... --execute-live                                            (one paid provider call)

``scripts/c97_chat_smoke.py`` only makes the project importable; all logic is here. There is no chat
HTTP route yet, so the test drives the real service entry points directly: ``validate_question``,
``canonical_request_sha256``, ``register_request`` and ``run_chat_pipeline``.

What it does
------------
Default (no flag): S0 preflight only. It reads the scratch database inside READ ONLY transactions and
never registers a request, creates an attempt, reserves tokens or calls the provider.

``--execute-live`` (only after S0 passed):
  S1  one real, answerable request for the S1 owner: exactly ONE provider call, then every invariant
      is re-verified from the database and from an independent retrieval;
  S2  the same idempotency key again: the stored result must come back, with zero provider calls;
  S3  a user with no usable corpus asks: ``no_context``, no attempt, no reservation, zero calls;
  S4  blank, over-long and NUL questions are refused by ``validate_question`` before registration.
S2-S4 get a provider that raises if it is ever called. If S1 ends UNCERTAIN, or its request does not
reach a final state, everything after it is skipped: nothing is retried and no second call is made.

The one-call cap has two layers (``chat_smoke_capture``): a transport that lets exactly one HTTP
request through, and a provider wrapper that lets exactly one call through. A 429 would normally make
the pipeline sleep and retry once; the injected ``sleep`` raises instead, so the retry never starts.

Safety, in this order; the first failure stops the run with exit code 2 and nothing is read or written:
 1. ``--out-dir`` is absolute, exists, is outside the repository and is not under ``eval/dataset``; the
    report file is created EXCLUSIVELY (never overwritten) before anything else happens, so a paid call
    can never be followed by a report that cannot be written;
 2. static checks (``check_static_safety`` plus): development environment set explicitly, host exactly
    ``localhost`` or ``127.0.0.1``, port exactly the contract port, database name exactly the contract
    database and never ``documind_db``;
 3. chat settings and the LangSmith tracing guard (``get_ready_chat_settings``), then the approved question
    through ``validate_question``;
 4. the live database: ``SELECT current_database()`` equals the contract, migration revision equals the
    contract head, the owners, the corpus and document counts equal the contract, usability is decided by
    the production ``retrievable_filter``;
 5. the embedder: the exact embedding id, loaded offline through ``backfill_preflight.run_preflight``.

This command never runs migrations and never creates or drops anything. Its only writes are the chat rows
S1-S3 create through the production services in the scratch database, and the evidence file.

Reports and output contain no API key, database password, URL, environment, extracted text or reasoning
content; exceptions are reported by class name only. The approved question is part of the evidence by
decision of the C9.7 brief; it is never logged. Exit codes: 0 everything required passed, 1 a required
check failed, 2 refused (nothing was done), 3 UNCERTAIN (a provider call may have been billed).
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import secrets
import subprocess
import sys
from collections.abc import Callable, Iterator, Mapping, MutableMapping, Sequence
from dataclasses import dataclass, field
from datetime import date, datetime, timezone
from pathlib import Path
from typing import Any, Final, TextIO

import httpx
from sqlalchemy import func, select, text
from sqlalchemy.engine import make_url
from sqlalchemy.orm import Session

from app.core.chat_config import MAX_COMPLETION_TOKENS, TOP_K, ChatSettings
from app.models.chunk import DocumentChunk
from app.models.document import Document
from app.rag import chat_error_codes as codes
from app.rag.backfill_preflight import PreflightError, run_preflight
from app.rag.backfill_safety import (
    check_live_database,
    check_static_safety,
    default_repo_root,
    inspect_filesystem,
)
from app.rag.chat_citations import resolve_citations
from app.rag.chat_idempotency import canonical_request_sha256
from app.rag.chat_pipeline import PipelineOutcome, PipelineResult, run_chat_pipeline
from app.rag.chat_prompt import BuiltPrompt, build_prompt
from app.rag.chat_provider import ChatProvider
from app.rag.chat_quota_usage import get_daily_usage, utc_day_bounds
from app.rag.chat_request_registration import (
    RegistrationOutcome,
    RegistrationResult,
    register_request,
)
from app.rag.chat_request_validation import (
    QuestionProblem,
    QuestionValidationError,
    validate_question,
)
from app.rag.chat_smoke_capture import (
    CapturingTransport,
    ForbiddenProvider,
    RecordingProvider,
)
from app.rag.indexing_service import retrievable_filter
from app.rag.retrieval import retrieve_chunks
from app.rag.snapshot_cli import Runtime, _ascii, _inside, _resolve, load_runtime

EXIT_OK = 0
EXIT_FAILURE = 1
EXIT_REFUSED = 2
EXIT_UNCERTAIN = 3

PRODUCTION_DATABASE = "documind_db"
ALLOWED_HOSTS = ("localhost", "127.0.0.1")
OPERATION = "chat.smoke.ask"  # request-hash operation name; C10 chooses its own
# Report shape. 2: attempt evidence carries "purpose"; S0 adds the attempt_purpose_column
# check and S1 the attempt_purpose_generation check.
SCHEMA_VERSION = 2

APPROVED_QUESTION = (
    "In a Kubernetes deployment of a FastAPI application, where should replication be managed, "
    "and why does the guide recommend running a single Uvicorn process per application container "
    "instead of multiple workers?"
)

# Documented, provisional provider parameters (C9.3). The smoke test only COMPARES what was sent.
DOCUMENTED_TEMPERATURE = 0.2
DOCUMENTED_REASONING_EFFORT = "low"


@dataclass(frozen=True, slots=True)
class SmokeContract:
    """Everything the approved smoke test is allowed to touch. Defaults are the approved values."""

    database: str = "documind_c97_smoke"
    port: int = 5434
    migration_head: str = "51f6dc6e031b"
    embedding_id: str = (
        "intfloat/multilingual-e5-small@614241f622f53c4eeff9890bdc4f31cfecc418b3"
    )
    s1_owner_id: int = 10
    s1_expected_usable_documents: int = 6
    s1_expected_usable_chunks: int = 176
    s1_document_id: int = 56
    s1_filename: str = "fastapi-deployment-docker-en.md"
    s1_description: str = "eval-corpus-v1:fastapi-deployment-docker-en"
    s1_extracted_chars: int = 28_836
    s3_owner_id: int = 1
    question: str = APPROVED_QUESTION
    max_paid_calls: int = 1
    max_completion_tokens: int = MAX_COMPLETION_TOKENS
    temperature: float = DOCUMENTED_TEMPERATURE
    reasoning_effort: str = DOCUMENTED_REASONING_EFFORT


DEFAULT_CONTRACT = SmokeContract()

_REPORT_MARKER = '{"overall": "IN_PROGRESS"}\n'


# ---------------------------------------------------------------------------------------------
# small value types
# ---------------------------------------------------------------------------------------------


class RetrySuppressedError(Exception):
    """Raised by the injected ``sleep``: the pipeline's one 429 retry must not start."""


class SmokeRefusedError(Exception):
    """The live wiring does not match the approved contract; raised before any provider call."""


class ReportLeakError(Exception):
    """A secret would have been written into the report."""


@dataclass(frozen=True, slots=True)
class Check:
    name: str
    ok: bool
    detail: str = ""
    required: bool = True

    def as_dict(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "ok": self.ok,
            "required": self.required,
            "detail": self.detail,
        }


def _passed(checks: Sequence[Check]) -> bool:
    return all(c.ok for c in checks if c.required)


@dataclass(slots=True)
class Deps:
    """Everything with a side effect, injectable for tests. ``default_deps`` builds the real ones."""

    runtime_loader: Callable[[], Runtime]
    settings_loader: Callable[[], ChatSettings]
    embedding_id_loader: Callable[[], str]
    embedder_factory: Callable[[], Any]
    session_factory: Callable[[Runtime], Session]
    provider_factory: Callable[[ChatSettings, httpx.Client], ChatProvider]
    transport_factory: Callable[[], httpx.BaseTransport]
    key_factory: Callable[[str], str]
    clock: Callable[[], datetime]
    git_reader: Callable[[Path], dict[str, Any]]
    code_hasher: Callable[[Path], dict[str, str]]
    filesystem_inspector: Callable[..., Any] = inspect_filesystem


def _default_settings_loader() -> ChatSettings:
    from app.core.chat_readiness import get_ready_chat_settings

    return get_ready_chat_settings()


def _default_embedding_id() -> str:
    from app.core.config import settings

    return f"{settings.embedding_model_id}@{settings.embedding_model_revision}"


def _default_embedder() -> Any:
    from app.rag.embedder import get_embedder

    return get_embedder()


def _default_provider(
    settings: ChatSettings, http_client: httpx.Client
) -> ChatProvider:
    from app.rag.chat_provider_groq import (
        GroqChatProvider,  # imports the Groq SDK: lazy on purpose
    )

    provider = GroqChatProvider(settings, http_client=http_client)
    # The SDK retries by itself (default 2) unless told otherwise; its retries bypass the pipeline's
    # injected sleep. The adapter sets max_retries=0; refuse, before anything is registered, if the
    # constructed client does not actually have it.
    retries = getattr(getattr(provider, "_client", None), "max_retries", None)
    if type(retries) is not int or retries != 0:
        provider.close()
        raise SmokeRefusedError("the Groq SDK client does not have max_retries == 0")
    return provider


def _default_key(scenario: str) -> str:
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")  # noqa: UP017
    return f"c97-smoke-{scenario}-{stamp}-{secrets.token_hex(4)}"


def git_info(repo_root: Path) -> dict[str, Any]:
    """HEAD and the number of modified TRACKED files; both None if git cannot answer."""
    try:
        head = subprocess.run(
            ["git", "-C", str(repo_root), "rev-parse", "HEAD"],
            capture_output=True,
            text=True,
            timeout=15,
            check=False,
        )
        status = subprocess.run(
            [
                "git",
                "-C",
                str(repo_root),
                "status",
                "--porcelain",
                "--untracked-files=no",
            ],
            capture_output=True,
            text=True,
            timeout=30,
            check=False,
        )
    except (OSError, subprocess.SubprocessError):
        return {"commit": None, "tracked_modified_files": None}
    commit = head.stdout.strip()
    if head.returncode != 0 or len(commit) != 40 or status.returncode != 0:
        return {"commit": None, "tracked_modified_files": None}
    return {
        "commit": commit,
        "tracked_modified_files": len(
            [x for x in status.stdout.splitlines() if x.strip()]
        ),
    }


_HASHED_FILES = (
    "app/rag/chat_smoke_cli.py",
    "app/rag/chat_smoke_capture.py",
    "app/rag/chat_pipeline.py",
)


def code_hashes(repo_root: Path) -> dict[str, str]:
    """SHA-256 of the files that define this run (the new modules are not committed yet)."""
    out: dict[str, str] = {}
    for name in _HASHED_FILES:
        try:
            out[name] = hashlib.sha256((repo_root / name).read_bytes()).hexdigest()
        except OSError:
            out[name] = "unreadable"
    return out


def default_deps() -> Deps:
    return Deps(
        runtime_loader=load_runtime,
        settings_loader=_default_settings_loader,
        embedding_id_loader=_default_embedding_id,
        embedder_factory=_default_embedder,
        session_factory=lambda runtime: Session(runtime.engine),
        provider_factory=_default_provider,
        transport_factory=httpx.HTTPTransport,
        key_factory=_default_key,
        clock=lambda: datetime.now(timezone.utc),  # noqa: UP017
        git_reader=git_info,
        code_hasher=code_hashes,
    )


# ---------------------------------------------------------------------------------------------
# arguments and the output file
# ---------------------------------------------------------------------------------------------


def _non_blank(value: str) -> str:
    if not value.strip():
        raise argparse.ArgumentTypeError("must not be empty")
    return value


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="c97_chat_smoke.py",
        description="C9.7 Groq smoke test. Without --execute-live only the preflight runs and no provider "
        "call is made.",
        allow_abbrev=False,
    )
    parser.add_argument(
        "--database",
        required=True,
        type=_non_blank,
        help="must equal the approved scratch database name, the URL's database and the server's",
    )
    parser.add_argument(
        "--out-dir",
        required=True,
        type=_non_blank,
        help="existing absolute folder outside the repository for the evidence file",
    )
    parser.add_argument(
        "--execute-live",
        action="store_true",
        help="make the ONE approved paid provider call (S1) and run S2-S4",
    )
    return parser


def check_out_dir(raw: str, repo_root: Path, err: TextIO) -> Path | None:
    """The resolved evidence folder, or None after printing why it was refused."""
    path = Path(raw)
    if not path.is_absolute():
        print("REFUSED: --out-dir must be an absolute path.", file=err)
        return None
    if not path.is_dir():
        print("REFUSED: --out-dir must be an existing folder.", file=err)
        return None
    if _inside(path, repo_root):
        print(
            "REFUSED: --out-dir must be outside the repository (and never under eval/dataset).",
            file=err,
        )
        return None
    resolved = _resolve(path)
    return resolved if resolved is not None else None


def create_report_file(
    folder: Path, mode: str, stamp: str, err: TextIO
) -> tuple[Path, TextIO] | None:
    """Create the report file exclusively, with a marker. None (after printing) if it exists or fails."""
    path = folder / f"c9_7_smoke_{mode}_{stamp}.json"
    try:
        handle = open(path, "x", encoding="utf-8", newline="\n")  # noqa: SIM115 - kept open until the end
    except FileExistsError:
        print(
            "REFUSED: the report file already exists; a report is never overwritten.",
            file=err,
        )
        return None
    except OSError as exc:
        print(
            f"REFUSED: the report file could not be created ({type(exc).__name__}).",
            file=err,
        )
        return None
    handle.write(_REPORT_MARKER)
    handle.flush()
    return path, handle


REDACTED: Final = "[REDACTED]"


def _walk_strings(node: Any) -> Iterator[str]:
    if isinstance(node, str):
        yield node
    elif isinstance(node, Mapping):
        for key, value in node.items():
            yield from _walk_strings(key)
            yield from _walk_strings(value)
    elif isinstance(node, (list, tuple)):
        for item in node:
            yield from _walk_strings(item)


def _redact_tree(node: Any, pattern: re.Pattern[str]) -> tuple[Any, int]:
    """Copy of ``node`` with every secret occurrence in any string (key or value) replaced."""
    if isinstance(node, str):
        return pattern.subn(REDACTED, node)[0], len(pattern.findall(node))
    if isinstance(node, Mapping):
        out: dict[Any, Any] = {}
        total = 0
        for key, value in node.items():
            new_key, k_count = _redact_tree(key, pattern)
            new_value, v_count = _redact_tree(value, pattern)
            out[new_key] = new_value
            total += k_count + v_count
        return out, total
    if isinstance(node, (list, tuple)):
        items = [_redact_tree(item, pattern) for item in node]
        return [i[0] for i in items], sum(i[1] for i in items)
    return node, 0


def serialize_report(report: Mapping[str, Any], secret_values: Sequence[str]) -> str:
    """JSON text of the report with every secret occurrence redacted, whatever the secret's length.

    Secrets are removed from the data (all strings, keys included) in one pass before serialising,
    so the JSON stays valid and a short secret cannot damage the structure. The serialised text is
    then parsed again and every decoded string is checked; ReportLeakError if anything survives.
    The number of redactions is recorded as ``credential_redactions`` (never the values).
    """
    secrets_longest_first = sorted(
        {s for s in secret_values if isinstance(s, str) and s}, key=len, reverse=True
    )
    if secrets_longest_first:
        pattern = re.compile("|".join(re.escape(s) for s in secrets_longest_first))
        redacted, count = _redact_tree(report, pattern)
    else:
        pattern = None
        redacted, count = dict(report), 0
    redacted = dict(redacted)
    redacted["credential_redactions"] = count
    body = (
        json.dumps(redacted, indent=2, sort_keys=True, ensure_ascii=True, default=str)
        + "\n"
    )
    if pattern is not None:
        parsed = json.loads(body)
        parsed.pop("credential_redactions", None)  # our own key, not report content
        for string in _walk_strings(parsed):
            if pattern.search(string.replace(REDACTED, "")):
                raise ReportLeakError("a secret value would appear in the report")
    return body


def finish_report(
    handle: TextIO, report: Mapping[str, Any], secret_values: Sequence[str]
) -> None:
    """Replace the marker (our own, still-open file) with the final report."""
    try:
        body = serialize_report(report, secret_values)
    except ReportLeakError:
        body = (
            json.dumps(
                {
                    "overall": "REPORT_BLOCKED",
                    "reason": "a secret value would have been written",
                }
            )
            + "\n"
        )
    handle.seek(0)
    handle.truncate()
    handle.write(body)
    handle.flush()
    try:
        os.fsync(handle.fileno())
    except OSError:
        pass
    handle.close()


# ---------------------------------------------------------------------------------------------
# S0: preflight
# ---------------------------------------------------------------------------------------------


@dataclass(slots=True)
class Preflight:
    ok: bool = False
    failed_stage: str | None = None
    checks: list[Check] = field(default_factory=list)
    facts: dict[str, Any] = field(default_factory=dict)
    settings: ChatSettings | None = None
    embedder: Any = None
    runtime: Runtime | None = None


def static_failures(
    contract: SmokeContract,
    runtime: Runtime,
    database_arg: str,
    *,
    environ: Mapping[str, str],
    cwd: Path,
    repo_root: Path,
    filesystem: Any,
) -> list[str]:
    """Every static refusal, as fixed strings. Nothing is contacted."""
    failures: list[str] = []
    if contract.database == PRODUCTION_DATABASE:
        failures.append("the contract names the production database")
    if database_arg == PRODUCTION_DATABASE:
        failures.append("--database is the production database")
    if database_arg != contract.database:
        failures.append(f"--database must be exactly '{_ascii(contract.database)}'")
    report = check_static_safety(
        database_url=runtime.database_url,
        environment=runtime.environment,
        environment_explicit=runtime.environment_explicit,
        expected_database=contract.database,
        cwd=cwd,
        repo_root=repo_root,
        upload_root=runtime.upload_root,
        filesystem=filesystem,
        environ=environ,
    )
    failures.extend(f"[{f.check.value}] {_ascii(f.message)}" for f in report.failures)
    try:
        url = make_url(runtime.database_url)
    except Exception:  # noqa: BLE001 - the message could echo the URL
        failures.append("the database URL could not be parsed")
        return failures
    if url.host not in ALLOWED_HOSTS:
        failures.append("the database host must be exactly localhost or 127.0.0.1")
    if url.port != contract.port:
        failures.append(f"the database port must be exactly {contract.port}")
    if url.database == PRODUCTION_DATABASE:
        failures.append("the database URL names the production database")
    return failures


def _read_only(db: Session) -> None:
    db.execute(text("SET TRANSACTION READ ONLY"))


def check_attempt_purpose_column(db: Session) -> Check:
    """The attempt table must have ``purpose``: the pipeline and S1 read it."""
    columns = db.execute(
        text(
            "SELECT count(*) FROM information_schema.columns WHERE table_schema = current_schema()"
            " AND table_name = 'chat_request_attempts' AND column_name = 'purpose'"
        )
    ).scalar_one()
    return Check(
        "attempt_purpose_column",
        columns == 1,
        ""
        if columns == 1
        else "incompatible schema: chat_request_attempts.purpose is missing",
    )


def check_attempt_purposes(attempts: list[dict[str, Any]]) -> Check:
    """S1 may hold generation attempts only; a missing purpose is not assumed to be one."""
    purposes = [str(a.get("purpose")) for a in attempts]
    return Check(
        "attempt_purpose_generation",
        bool(purposes) and all(p == "generation" for p in purposes),
        f"purposes: {', '.join(purposes) or 'no attempt'}",
    )


def read_database_facts(
    db: Session, contract: SmokeContract
) -> tuple[list[Check], dict[str, Any]]:
    """All S0 database checks, in one READ ONLY transaction. The caller owns ``db``."""
    checks: list[Check] = []
    facts: dict[str, Any] = {}
    _read_only(db)
    if db.execute(text("SHOW transaction_read_only")).scalar_one() != "on":
        checks.append(
            Check("read_only_transaction", False, "the transaction is not read only")
        )
        return checks, facts
    checks.append(Check("read_only_transaction", True))

    failure = check_live_database(db, contract.database)
    checks.append(
        Check(
            "current_database",
            failure is None,
            "" if failure is None else _ascii(failure.message),
        )
    )
    if failure is not None:
        return checks, facts

    revisions = [
        r[0] for r in db.execute(text("SELECT version_num FROM alembic_version")).all()
    ]
    facts["migration_revision"] = revisions[0] if len(revisions) == 1 else None
    checks.append(
        Check(
            "migration_head",
            revisions == [contract.migration_head],
            f"expected {contract.migration_head}, found {revisions if len(revisions) != 1 else revisions[0]}",
        )
    )
    checks.append(check_attempt_purpose_column(db))

    wanted = [contract.s1_owner_id, contract.s3_owner_id]
    present = {
        r[0]
        for r in db.execute(
            text("SELECT id FROM users WHERE id = ANY(:ids)"), {"ids": wanted}
        ).all()
    }
    checks.append(Check("s1_owner_exists", contract.s1_owner_id in present))
    checks.append(Check("s3_owner_exists", contract.s3_owner_id in present))
    checks.append(Check("owners_differ", contract.s1_owner_id != contract.s3_owner_id))

    usable = retrievable_filter(contract.embedding_id)

    def corpus(owner: int) -> dict[str, int]:
        total = db.execute(
            select(func.count(Document.id)).where(Document.owner_id == owner)
        ).scalar_one()
        usable_docs = db.execute(
            select(func.count(Document.id)).where(Document.owner_id == owner, usable)
        ).scalar_one()
        usable_chunks = db.execute(
            select(func.count(DocumentChunk.id))
            .select_from(DocumentChunk)
            .join(Document, DocumentChunk.document_id == Document.id)
            .where(Document.owner_id == owner, usable)
        ).scalar_one()
        return {
            "documents": int(total),
            "usable_documents": int(usable_docs),
            "usable_chunks": int(usable_chunks),
        }

    s1 = corpus(contract.s1_owner_id)
    s3 = corpus(contract.s3_owner_id)
    facts["s1_corpus"], facts["s3_corpus"] = s1, s3
    checks.append(
        Check(
            "s1_corpus_as_expected",
            s1["usable_documents"] == contract.s1_expected_usable_documents
            and s1["usable_chunks"] == contract.s1_expected_usable_chunks,
            f"usable documents {s1['usable_documents']} (expected {contract.s1_expected_usable_documents}), "
            f"usable chunks {s1['usable_chunks']} (expected {contract.s1_expected_usable_chunks})",
        )
    )
    checks.append(
        Check(
            "s3_owner_has_no_usable_corpus",
            s3["usable_documents"] == 0 and s3["usable_chunks"] == 0,
            f"usable documents {s3['usable_documents']}, usable chunks {s3['usable_chunks']}",
        )
    )

    row = db.execute(
        select(
            Document.id,
            Document.owner_id,
            Document.filename,
            Document.description,
            func.char_length(Document.extracted_text),
        ).where(Document.id == contract.s1_document_id)
    ).one_or_none()
    document_ok = (
        row is not None
        and row[1] == contract.s1_owner_id
        and row[2] == contract.s1_filename
        and row[3] == contract.s1_description
        and row[4] == contract.s1_extracted_chars
    )
    checks.append(
        Check(
            "s1_document_identity",
            document_ok,
            "owner, filename, description and text length",
        )
    )
    document_usable = (
        db.execute(
            select(func.count(Document.id)).where(
                Document.id == contract.s1_document_id,
                Document.owner_id == contract.s1_owner_id,
                usable,
            )
        ).scalar_one()
        == 1
    )
    checks.append(
        Check("s1_document_usable", document_usable, "production retrievable_filter")
    )
    if row is not None:
        facts["s1_document"] = {
            "id": row[0],
            "filename": row[2],
            "description": row[3],
            "extracted_chars": row[4],
        }
    return checks, facts


def run_preflight_stage(
    contract: SmokeContract,
    database_arg: str,
    deps: Deps,
    *,
    environ: Mapping[str, str],
    cwd: Path,
    repo_root: Path,
) -> Preflight:
    """S0. Stops at the first failing stage; later stages are then not run. No write of any kind."""
    pre = Preflight()

    def stage(name: str, checks: Sequence[Check]) -> bool:
        pre.checks.extend(checks)
        if not _passed(checks):
            pre.failed_stage = name
            return False
        return True

    # 1. static, nothing contacted
    try:
        runtime = deps.runtime_loader()
    except Exception as exc:  # noqa: BLE001
        stage(
            "static",
            [
                Check(
                    "application_configuration",
                    False,
                    f"could not load ({type(exc).__name__})",
                )
            ],
        )
        return pre
    pre.runtime = runtime
    filesystem = deps.filesystem_inspector(
        repo_root, runtime.upload_dir, runtime.upload_root
    )
    failures = static_failures(
        contract,
        runtime,
        database_arg,
        environ=environ,
        cwd=cwd,
        repo_root=repo_root,
        filesystem=filesystem,
    )
    if not stage("static", [Check("static_safety", not failures, "; ".join(failures))]):
        return pre

    # 2. chat settings + tracing guard (the guard runs inside get_ready_chat_settings)
    try:
        pre.settings = deps.settings_loader()
        # CP3.1: the scenarios here expect no_context, so general answers must be off.
        if getattr(pre.settings, "general_answers_enabled", False) is not False:
            settings_checks = [
                Check(
                    "chat_settings_and_tracing_guard", False, "general_answers_enabled"
                )
            ]
        # CP6.2: the scenarios rebuild the document prompt, so hybrid answers must be off.
        elif getattr(pre.settings, "hybrid_answers_enabled", False) is not False:
            settings_checks = [
                Check(
                    "chat_settings_and_tracing_guard", False, "hybrid_answers_enabled"
                )
            ]
        else:
            settings_checks = [Check("chat_settings_and_tracing_guard", True)]
    except Exception as exc:  # noqa: BLE001 - class name only: messages may name variables
        settings_checks = [
            Check("chat_settings_and_tracing_guard", False, type(exc).__name__)
        ]
    if not stage("chat_settings", settings_checks):
        return pre

    # 3. the approved question
    try:
        validate_question(contract.question)
        question_checks = [Check("question_valid", True)]
    except QuestionValidationError as exc:
        question_checks = [Check("question_valid", False, exc.problem.value)]
    if not stage("question", question_checks):
        return pre

    # 4. the database, read only
    try:
        with deps.session_factory(runtime) as db, db.begin():
            db_checks, pre.facts = read_database_facts(db, contract)
    except Exception as exc:  # noqa: BLE001
        db_checks = [Check("database_read", False, type(exc).__name__)]
    if not stage("database", db_checks):
        return pre

    # 5. the embedding id, then the embedder offline
    try:
        configured = deps.embedding_id_loader()
    except Exception as exc:  # noqa: BLE001
        configured = None
        id_detail = type(exc).__name__
    else:
        id_detail = "configured embedding id differs from the contract"
    if not stage(
        "embedding_id",
        [
            Check(
                "embedding_id_matches_contract",
                configured == contract.embedding_id,
                id_detail,
            )
        ],
    ):
        return pre
    try:
        embedder = deps.embedder_factory()
        result = run_preflight(embedder, expected_embedding_id=contract.embedding_id)
        pre.embedder = result.embedder
        pre.facts["embedder"] = {
            "embedding_id": result.embedding_id,
            "embedding_dim": result.embedding_dim,
            "offline_set_before_imports": result.offline_set_before_imports,
        }
        embedder_checks = [Check("embedder_offline_preflight", True)]
    except PreflightError as exc:
        embedder_checks = [
            Check(
                "embedder_offline_preflight",
                False,
                f"{exc.stage.value}{'' if not exc.error_type else ' ' + exc.error_type}",
            )
        ]
    except Exception as exc:  # noqa: BLE001
        embedder_checks = [
            Check("embedder_offline_preflight", False, type(exc).__name__)
        ]
    if not stage("embedder", embedder_checks):
        return pre

    pre.ok = True
    return pre


# ---------------------------------------------------------------------------------------------
# one submission through the real service entry points
# ---------------------------------------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class Submission:
    registration: RegistrationResult
    pipeline: PipelineResult | None  # None only for KEY_REUSED_DIFFERENT_REQUEST


def _no_retry_sleep(seconds: float) -> None:
    raise RetrySuppressedError


def submit_question(
    deps: Deps,
    runtime: Runtime,
    *,
    owner_id: int,
    key: str,
    question: str,
    provider: ChatProvider,
    settings: ChatSettings,
    embedder: Any,
) -> Submission:
    """The sequence the C10 route will use: validate, hash, register, run the pipeline.

    ``validate_question`` runs FIRST, so a refused question never reaches ``register_request``.
    """
    validate_question(question)
    request_hash = canonical_request_sha256(OPERATION, None, question, {})
    with deps.session_factory(runtime) as db:
        registration = register_request(
            db, owner_id, key, request_hash, conversation_id=None
        )
        if registration.outcome is RegistrationOutcome.KEY_REUSED_DIFFERENT_REQUEST:
            return Submission(registration, None)
        result = run_chat_pipeline(
            db,
            owner_id=owner_id,
            request_id=registration.request_id,
            question=question,
            provider=provider,
            settings=settings,
            embedder=embedder,
            sleep=_no_retry_sleep,
        )
    return Submission(registration, result)


# ---------------------------------------------------------------------------------------------
# database evidence (read only)
# ---------------------------------------------------------------------------------------------


def _rows(db: Session, sql: str, **params: Any) -> list[Any]:
    return list(db.execute(text(sql), params).all())


def persisted_usage(db: Session, owner_id: int, day: date) -> tuple[int, int]:
    """(settled, running_reserved) tokens of the owner's attempts started in the UTC day, by raw SQL.

    The same rule as ``get_daily_usage``, written independently so the two can disagree.
    """
    start, end = utc_day_bounds(day)
    row = db.execute(
        text(
            "SELECT coalesce(sum(a.charged_tokens) FILTER (WHERE a.status <> 'running'), 0),"
            "       coalesce(sum(a.reserved_tokens) FILTER (WHERE a.status = 'running'), 0)"
            " FROM chat_request_attempts a JOIN chat_requests r ON r.id = a.request_id"
            " WHERE r.owner_id = :o AND a.llm_started_at >= :s AND a.llm_started_at < :e"
        ),
        {"o": owner_id, "s": start, "e": end},
    ).one()
    return int(row[0]), int(row[1])


def table_counts(
    deps: Deps, runtime: Runtime, owners: Sequence[int], day: date
) -> dict[str, Any]:
    """Row counts of the chat tables plus each owner's persisted usage, in one read-only transaction."""
    with deps.session_factory(runtime) as db, db.begin():
        _read_only(db)
        out: dict[str, Any] = {
            table: int(db.execute(text(f"SELECT count(*) FROM {table}")).scalar_one())
            for table in (
                "chat_requests",
                "chat_request_attempts",
                "conversations",
                "messages",
                "message_citations",
            )
        }
        out["usage"] = {str(o): persisted_usage(db, o, day) for o in owners}
    return out


def request_evidence(deps: Deps, runtime: Runtime, request_id: int) -> dict[str, Any]:
    """Request, attempts, messages and citations of one request, read only."""
    with deps.session_factory(runtime) as db, db.begin():
        _read_only(db)
        request = db.execute(
            text(
                "SELECT id, owner_id, status, error_code, conversation_id, user_message_id, assistant_message_id,"
                " completed_at IS NOT NULL FROM chat_requests WHERE id = :r"
            ),
            {"r": request_id},
        ).one_or_none()
        attempts = _rows(
            db,
            "SELECT id, attempt_number, status, reserved_tokens, prompt_tokens, completion_tokens,"
            " charged_tokens, error_code, llm_started_at, finished_at, purpose"
            " FROM chat_request_attempts WHERE request_id = :r ORDER BY attempt_number",
            r=request_id,
        )
        evidence: dict[str, Any] = {
            "request": None
            if request is None
            else {
                "id": request[0],
                "owner_id": request[1],
                "status": request[2],
                "error_code": request[3],
                "conversation_id": request[4],
                "user_message_id": request[5],
                "assistant_message_id": request[6],
                "completed": bool(request[7]),
            },
            "attempts": [
                {
                    "id": a[0],
                    "attempt_number": a[1],
                    "status": a[2],
                    "reserved_tokens": a[3],
                    "prompt_tokens": a[4],
                    "completion_tokens": a[5],
                    "charged_tokens": a[6],
                    "error_code": a[7],
                    "llm_started_at": a[8],
                    "finished_at": a[9],
                    "purpose": a[10],
                }
                for a in attempts
            ],
            "messages": [],
            "conversation_owner_id": None,
            "citations": [],
        }
        conversation_id = None if request is None else request[4]
        if conversation_id is not None:
            owner = db.execute(
                text("SELECT owner_id FROM conversations WHERE id = :c"),
                {"c": conversation_id},
            ).scalar_one_or_none()
            evidence["conversation_owner_id"] = owner
            evidence["messages"] = [
                {"id": m[0], "seq": m[1], "role": m[2], "content": m[3]}
                for m in _rows(
                    db,
                    "SELECT id, seq, role, content FROM messages WHERE conversation_id = :c ORDER BY seq",
                    c=conversation_id,
                )
            ]
        assistant_id = None if request is None else request[6]
        if assistant_id is not None:
            evidence["citations"] = [
                {
                    "ordinal": c[0],
                    "marker": c[1],
                    "chunk_id": c[2],
                    "document_id": c[3],
                    "chunk_index": c[4],
                    "start_offset": c[5],
                    "end_offset": c[6],
                    "page_start": c[7],
                    "page_end": c[8],
                    "span_sha256": c[9],
                    "source_version": c[10],
                    "source_sha256": c[11],
                }
                for c in _rows(
                    db,
                    "SELECT ordinal, marker, chunk_id, document_id, chunk_index, start_offset, end_offset,"
                    " page_start, page_end, span_sha256, source_version, source_sha256"
                    " FROM message_citations WHERE message_id = :m ORDER BY ordinal",
                    m=assistant_id,
                )
            ]
    return evidence


_CHUNK_FIELDS = (
    "document_id",
    "chunk_index",
    "start_offset",
    "end_offset",
    "page_start",
    "page_end",
    "span_sha256",
)


def independent_prompt(
    deps: Deps, runtime: Runtime, contract: SmokeContract, embedder: Any
) -> tuple[BuiltPrompt, list[Any]]:
    """Retrieve and build the prompt again, outside the pipeline (free, local, read only)."""
    vector = embedder.embed_query(contract.question)
    with deps.session_factory(runtime) as db, db.begin():
        _read_only(db)
        chunks = retrieve_chunks(
            db,
            owner_id=contract.s1_owner_id,
            query_vector=vector,
            embedding_id=embedder.embedding_id,
            top_k=TOP_K,
        )
    return build_prompt(contract.question, chunks), chunks


# ---------------------------------------------------------------------------------------------
# S1 verification
# ---------------------------------------------------------------------------------------------


def verify_s1(
    deps: Deps,
    runtime: Runtime,
    contract: SmokeContract,
    *,
    submission: Submission,
    evidence: dict[str, Any],
    recorder: RecordingProvider,
    transport: CapturingTransport | None,
    embedder: Any,
    baseline: tuple[date, int, int],
    settings: ChatSettings,
) -> tuple[list[Check], dict[str, Any]]:
    """Every S1 invariant, from the database and from an independent retrieval."""
    checks: list[Check] = []
    detail: dict[str, Any] = {}
    add = checks.append
    request, attempts = evidence["request"], evidence["attempts"]
    messages, citations = evidence["messages"], evidence["citations"]
    capture = None if transport is None else transport.capture
    summary = recorder.result_summary()

    add(
        Check(
            "pipeline_outcome_answered",
            submission.pipeline is not None
            and submission.pipeline.outcome is PipelineOutcome.ANSWERED,
            "" if submission.pipeline is None else submission.pipeline.outcome.value,
        )
    )
    add(
        Check(
            "request_succeeded",
            request is not None
            and request["status"] == "succeeded"
            and request["error_code"] is None
            and request["completed"]
            and None
            not in (
                request["conversation_id"],
                request["user_message_id"],
                request["assistant_message_id"],
            ),
            "status, error_code, completed_at and the three pointers",
        )
    )
    attempt = attempts[0] if len(attempts) == 1 else None
    add(
        Check(
            "single_attempt_succeeded",
            attempt is not None
            and attempt["status"] == "succeeded"
            and attempt["attempt_number"] == 1
            and attempt["error_code"] is None
            and attempt["llm_started_at"] is not None
            and attempt["finished_at"] is not None,
            f"{len(attempts)} attempt(s)",
        )
    )
    add(check_attempt_purposes(attempts))
    add(
        Check(
            "exactly_one_provider_call",
            recorder.calls_made == contract.max_paid_calls
            and recorder.calls_blocked == 0,
            f"made {recorder.calls_made}, blocked {recorder.calls_blocked}",
        )
    )
    if transport is not None:
        add(
            Check(
                "exactly_one_http_request",
                transport.requests_seen == 1 and transport.requests_blocked == 0,
                f"seen {transport.requests_seen}, blocked {transport.requests_blocked}",
            )
        )
    add(
        Check(
            "provider_result_completed_with_usage",
            summary is not None
            and summary["kind"] == "completed"
            and summary["total_tokens"] is not None,
        )
    )
    # HTTP-level facts the adapter normalises away
    add(
        Check(
            "http_status_200",
            capture is not None and capture.status_code == 200,
            "" if capture is None else str(capture.status_code),
        )
    )
    add(
        Check(
            "exactly_one_choice",
            capture is not None and capture.choices_count == 1,
            "" if capture is None else str(capture.choices_count),
        )
    )
    add(
        Check(
            "finish_reason_stop",
            capture is not None and capture.finish_reason == "stop",
            "" if capture is None else str(capture.finish_reason),
        )
    )
    add(
        Check(
            "http_usage_present",
            capture is not None
            and capture.prompt_tokens is not None
            and capture.completion_tokens is not None,
        )
    )
    expected_params = {
        "model": settings.model,
        "temperature": contract.temperature,
        "max_completion_tokens": contract.max_completion_tokens,
        "reasoning_effort": contract.reasoning_effort,
        "stream": False,
    }
    add(
        Check(
            "sent_parameters_as_documented",
            capture is not None and capture.sent_parameters == expected_params,
            ""
            if capture is None
            else json.dumps(capture.sent_parameters, sort_keys=True),
        )
    )

    # billing
    if (
        attempt is not None
        and summary is not None
        and summary["total_tokens"] is not None
    ):
        add(
            Check(
                "attempt_tokens_equal_provider_usage",
                attempt["prompt_tokens"] == summary["prompt_tokens"]
                and attempt["completion_tokens"] == summary["completion_tokens"],
            )
        )
        add(
            Check(
                "charge_equals_usage_total",
                attempt["charged_tokens"] == summary["total_tokens"],
                f"charged {attempt['charged_tokens']}, usage total {summary['total_tokens']}",
            )
        )
    else:
        add(
            Check(
                "attempt_tokens_equal_provider_usage", False, "missing attempt or usage"
            )
        )
        add(Check("charge_equals_usage_total", False, "missing attempt or usage"))
    http_triple = (
        (None, None, None)
        if capture is None
        else (capture.prompt_tokens, capture.completion_tokens, capture.total_tokens)
    )
    add(
        Check(
            "http_total_tokens_present",
            http_triple[2] is not None,
            ""
            if http_triple[2] is not None
            else "total_tokens missing in the HTTP usage",
        )
    )
    add(
        Check(
            "http_total_equals_prompt_plus_completion",
            None not in http_triple
            and http_triple[0] + http_triple[1] == http_triple[2],
            f"http usage {http_triple}",
        )
    )
    add(
        Check(
            "http_usage_equals_provider_usage",
            summary is not None
            and None not in http_triple
            and http_triple
            == (
                summary["prompt_tokens"],
                summary["completion_tokens"],
                summary["total_tokens"],
            ),
            f"http {http_triple}",
        )
    )

    # ledger
    if (
        attempt is not None
        and attempt["llm_started_at"] is not None
        and attempt["charged_tokens"] is not None
    ):
        attempt_day = attempt["llm_started_at"].astimezone(timezone.utc).date()  # noqa: UP017
        with deps.session_factory(runtime) as db:
            reported = get_daily_usage(db, contract.s1_owner_id, attempt_day)
        with deps.session_factory(runtime) as db, db.begin():
            _read_only(db)
            settled, running = persisted_usage(db, contract.s1_owner_id, attempt_day)
        base_day, base_settled, base_running = baseline
        if attempt_day != base_day:
            base_settled = base_running = (
                0  # a new UTC day: nothing could have been charged before
            )
        add(
            Check(
                "ledger_matches_persisted_attempts",
                (reported.settled_tokens, reported.running_reserved_tokens)
                == (settled, running)
                and reported.total_tokens == settled + running,
                f"get_daily_usage {reported.settled_tokens}/{reported.running_reserved_tokens}, "
                f"raw SQL {settled}/{running}",
            )
        )
        add(
            Check(
                "ledger_delta_equals_charge",
                settled - base_settled == attempt["charged_tokens"]
                and running == base_running,
                f"delta {settled - base_settled}, charge {attempt['charged_tokens']}",
            )
        )
        detail["ledger"] = {
            "day": attempt_day.isoformat(),
            "settled_tokens": reported.settled_tokens,
            "running_reserved_tokens": reported.running_reserved_tokens,
            "baseline_settled_tokens": base_settled,
        }
    else:
        add(Check("ledger_matches_persisted_attempts", False, "no settled attempt"))
        add(Check("ledger_delta_equals_charge", False, "no settled attempt"))

    # messages
    conversation_ok = (
        len(messages) == 2
        and [m["seq"] for m in messages] == [1, 2]
        and [m["role"] for m in messages] == ["user", "assistant"]
        and messages[0]["content"] == contract.question
        and request is not None
        and messages[0]["id"] == request["user_message_id"]
        and messages[1]["id"] == request["assistant_message_id"]
        and evidence["conversation_owner_id"] == contract.s1_owner_id
    )
    add(
        Check(
            "message_pair_consistent",
            conversation_ok,
            "two messages, seq 1/2, user then assistant, owner",
        )
    )
    answer = messages[1]["content"] if len(messages) == 2 else ""
    add(Check("answer_nonblank", bool(answer.strip())))

    # citations, against an independent retrieval of the same question
    try:
        prompt, retrieved = independent_prompt(deps, runtime, contract, embedder)
    except Exception as exc:  # noqa: BLE001
        add(Check("independent_retrieval", False, type(exc).__name__))
        return checks, detail
    add(
        Check(
            "independent_retrieval",
            True,
            f"{len(retrieved)} chunk(s), {len(prompt.sources)} rendered",
        )
    )
    if attempt is not None:
        add(
            Check(
                "reservation_reproduced",
                prompt.reservation_tokens == attempt["reserved_tokens"],
                f"independent {prompt.reservation_tokens}, stored {attempt['reserved_tokens']}",
            )
        )
    by_marker = {s.marker: s.chunk for s in prompt.sources}
    ordinals_ok = [c["ordinal"] for c in citations] == list(
        range(1, len(citations) + 1)
    )
    chunks_ok = all(
        c["marker"] in by_marker
        and c["chunk_id"] == by_marker[c["marker"]].chunk_id
        and all(c[f] == getattr(by_marker[c["marker"]], f) for f in _CHUNK_FIELDS)
        and c["source_version"] == by_marker[c["marker"]].source_version
        and c["source_sha256"] == by_marker[c["marker"]].source_sha256
        for c in citations
    )
    add(
        Check(
            "citation_rows_match_retrieved_chunks",
            ordinals_ok and chunks_ok,
            f"{len(citations)} citation row(s); ordinals contiguous: {ordinals_ok}",
        )
    )
    try:
        resolved = resolve_citations(answer, prompt.sources)
        resolves = resolved.text == answer and [
            (c.ordinal, c.marker, c.chunk.chunk_id) for c in resolved.citations
        ] == [(c["ordinal"], c["marker"], c["chunk_id"]) for c in citations]
        add(
            Check(
                "citation_markers_resolve",
                resolves,
                "stored answer re-resolved against the prompt sources",
            )
        )
        # Invalid markers stay in a published answer: observed, never a failure. A syntactic
        # count, not a measure of grounding or hallucination.
        add(
            Check(
                "answer_invalid_markers",
                resolved.invalid_marker_count == 0,
                f"{resolved.invalid_marker_count} invalid marker(s) outside code",
                required=False,
            )
        )
    except Exception as exc:  # noqa: BLE001
        add(Check("citation_markers_resolve", False, type(exc).__name__))
    cited_documents = sorted({c["document_id"] for c in citations})
    add(
        Check(
            "answer_has_citations",
            bool(citations),
            f"{len(citations)} citation(s)",
            required=False,
        )
    )
    add(
        Check(
            "citations_include_target_document",
            contract.s1_document_id in cited_documents,
            f"cited documents {cited_documents}",
            required=False,
        )
    )
    detail["retrieval"] = {
        "retrieved": [
            {
                "rank": i + 1,
                "chunk_id": c.chunk_id,
                "document_id": c.document_id,
                "chunk_index": c.chunk_index,
                "score": round(float(c.score), 6),
            }
            for i, c in enumerate(retrieved)
        ],
        "rendered_markers": [s.marker for s in prompt.sources],
        "dropped_chunk_ids": list(prompt.dropped_chunk_ids),
    }
    return checks, detail


def estimator_comparison(
    attempt: Mapping[str, Any] | None, capture_reasoning_tokens: int | None
) -> dict[str, Any]:
    """Reserved versus actual, and the prompt estimate versus the real prompt tokens. Report only."""
    if attempt is None or attempt.get("prompt_tokens") is None:
        return {"available": False}
    estimated = attempt["reserved_tokens"] - MAX_COMPLETION_TOKENS
    actual_prompt = attempt["prompt_tokens"]
    return {
        "available": True,
        "reserved_tokens": attempt["reserved_tokens"],
        "charged_tokens": attempt["charged_tokens"],
        "unused_reservation_tokens": attempt["reserved_tokens"]
        - (attempt["charged_tokens"] or 0),
        "estimated_prompt_tokens": estimated,
        "actual_prompt_tokens": actual_prompt,
        "estimate_minus_actual": estimated - actual_prompt,
        "estimate_over_actual": round(estimated / actual_prompt, 4)
        if actual_prompt
        else None,
        "estimate_covers_actual": estimated >= actual_prompt,
        "actual_completion_tokens": attempt["completion_tokens"],
        "completion_cap": MAX_COMPLETION_TOKENS,
        "reservation_covers_charge": attempt["reserved_tokens"]
        >= (attempt["charged_tokens"] or 0),
        "reasoning_tokens_reported": capture_reasoning_tokens,
        "note": "report only; the estimator and its weights are not changed in C9.7",
    }


# ---------------------------------------------------------------------------------------------
# the scenarios
# ---------------------------------------------------------------------------------------------


@dataclass(slots=True)
class Scenario:
    name: str
    status: str = "NOT_RUN"  # PASS | FAIL | UNCERTAIN | SKIPPED | NOT_RUN | ERROR
    checks: list[Check] = field(default_factory=list)
    detail: dict[str, Any] = field(default_factory=dict)

    def as_dict(self) -> dict[str, Any]:
        return {
            "status": self.status,
            "checks": [c.as_dict() for c in self.checks],
            **self.detail,
        }


def _finalise(scenario: Scenario) -> Scenario:
    scenario.status = "PASS" if _passed(scenario.checks) else "FAIL"
    return scenario


def _error(scenario: Scenario, exc: BaseException) -> Scenario:
    scenario.status = "ERROR"
    scenario.checks.append(Check("scenario_completed", False, type(exc).__name__))
    return scenario


def run_s1(
    deps: Deps, runtime: Runtime, contract: SmokeContract, pre: Preflight
) -> tuple[Scenario, dict[str, Any]]:
    """The one paid call. Returns the scenario and the handles later scenarios need."""
    scenario = Scenario("S1")
    handles: dict[str, Any] = {
        "request_id": None,
        "key": None,
        "recorder": None,
        "transport": None,
    }
    transport: CapturingTransport | None = None
    client: httpx.Client | None = None
    recorder: RecordingProvider | None = None
    try:
        settings = (
            deps.settings_loader()
        )  # the tracing guard again, immediately before the paid call
        now = deps.clock()
        base = table_counts(deps, runtime, [contract.s1_owner_id], now.date())
        baseline = (now.date(), *base["usage"][str(contract.s1_owner_id)])
        handles["baseline_counts"] = base

        transport = CapturingTransport(
            deps.transport_factory(), max_requests=contract.max_paid_calls
        )
        client = httpx.Client(transport=transport)
        recorder = RecordingProvider(
            deps.provider_factory(settings, client), max_calls=contract.max_paid_calls
        )
        handles.update(recorder=recorder, transport=transport)
        key = deps.key_factory("s1")
        handles["key"] = key

        suppressed = False
        pipeline_error: str | None = None
        submission: Submission | None = None
        try:
            submission = submit_question(
                deps,
                runtime,
                owner_id=contract.s1_owner_id,
                key=key,
                question=contract.question,
                provider=recorder,
                settings=settings,
                embedder=pre.embedder,
            )
        except RetrySuppressedError:
            suppressed = True
        except Exception as exc:  # noqa: BLE001 - class name only
            pipeline_error = type(exc).__name__
        scenario.detail["retry_suppressed"] = suppressed
        scenario.detail["pipeline_exception_class"] = pipeline_error
        scenario.detail["idempotency_key"] = (
            key  # not a secret; S2 replays exactly this key
        )

        with deps.session_factory(runtime) as db, db.begin():
            _read_only(db)
            found = db.execute(
                text(
                    "SELECT id FROM chat_requests WHERE owner_id = :o AND idempotency_key = :k"
                ),
                {"o": contract.s1_owner_id, "k": key},
            ).scalar_one_or_none()
        request_id = (
            found
            if found is not None
            else (submission.registration.request_id if submission else None)
        )
        handles["request_id"] = request_id
        evidence = (
            request_evidence(deps, runtime, request_id)
            if request_id is not None
            else {}
        )
        scenario.detail["evidence"] = _public_evidence(evidence)
        scenario.detail["provider_call"] = {
            "calls_made": recorder.calls_made,
            "calls_blocked": recorder.calls_blocked,
            "provider_latency_ms": recorder.latency_ms,
            "result": recorder.result_summary(),
            "raised_class": recorder.raised_class,
            "http": transport.capture.as_dict(),
            "http_requests_seen": transport.requests_seen,
            "http_requests_blocked": transport.requests_blocked,
        }

        attempts = evidence.get("attempts", [])
        uncertain = (
            any(a["status"] == "uncertain" for a in attempts)
            or recorder.raised_class is not None
            # any blocked request or call means a retry was attempted: the first request may have
            # been billed, so the outcome is UNCERTAIN whatever the pipeline recorded
            or transport.requests_blocked > 0
            or recorder.calls_blocked > 0
            or (
                recorder.calls_made >= 1
                and (
                    submission is None
                    or submission.pipeline is None
                    or submission.pipeline.outcome
                    in (
                        PipelineOutcome.STOPPED,
                        PipelineOutcome.INCONSISTENT,
                        PipelineOutcome.IN_PROGRESS_ELSEWHERE,
                        PipelineOutcome.NOT_FOUND,
                    )
                )
                and not suppressed
            )
        )
        if uncertain:
            scenario.status = "UNCERTAIN"
            scenario.checks.append(
                Check(
                    "provider_outcome_certain",
                    False,
                    "the call may have been billed; nothing is retried",
                )
            )
            return scenario, handles
        if suppressed:
            scenario.status = "FAIL"
            scenario.checks.append(
                Check(
                    "provider_returned_429",
                    False,
                    "rate limited; the pipeline's retry was suppressed (not billed)",
                )
            )
            return scenario, handles
        if (
            submission is None
            or submission.pipeline is None
            or submission.pipeline.outcome is not PipelineOutcome.ANSWERED
        ):
            scenario.checks.append(
                Check(
                    "pipeline_outcome_answered",
                    False,
                    "none"
                    if submission is None or submission.pipeline is None
                    else f"{submission.pipeline.outcome.value} {submission.pipeline.error_code or ''}".strip(),
                )
            )
            scenario.status = "FAIL"
            if pipeline_error:
                scenario.checks.append(
                    Check("pipeline_completed", False, pipeline_error)
                )
            return scenario, handles

        checks, detail = verify_s1(
            deps,
            runtime,
            contract,
            submission=submission,
            evidence=evidence,
            recorder=recorder,
            transport=transport,
            embedder=pre.embedder,
            baseline=baseline,
            settings=settings,
        )
        scenario.checks.extend(checks)
        scenario.detail.update(detail)
        attempt = attempts[0] if len(attempts) == 1 else None
        scenario.detail["estimator_calibration"] = estimator_comparison(
            attempt, transport.capture.reasoning_tokens
        )
        capture = transport.capture
        http_ok = (
            capture.status_code == 200
            and recorder.result is not None
            and recorder.result.kind.value == "completed"
        )
        scenario.detail["provider_parameters"] = {
            "sent": capture.sent_parameters,
            "http_request_succeeded": http_ok,
            "silent_acceptance_proven": False,
            "basis": "HTTP 200 with a COMPLETED result only shows the request was not rejected; a "
            "parameter that Groq silently ignores cannot be detected from the response",
            "response_model": capture.response_model,
            "changed_by_this_run": False,
        }
        scenario.detail["reasoning_content"] = {
            "read": False,
            "stored": False,
            "basis": "the capture copies only the choice count, finish_reason, model and numeric usage counts; "
            "the message and any reasoning field are never accessed",
        }
        _finalise(scenario)
    except Exception as exc:  # noqa: BLE001
        if recorder is not None and recorder.calls_made >= 1:
            scenario.status = "UNCERTAIN"
            scenario.checks.append(
                Check(
                    "provider_outcome_certain",
                    False,
                    f"error after the call ({type(exc).__name__})",
                )
            )
        else:
            _error(scenario, exc)
    finally:
        if client is not None:
            client.close()
    return scenario, handles


def _public_evidence(evidence: Mapping[str, Any]) -> dict[str, Any]:
    """The evidence for the report: ids, statuses, tokens, the answer and the citation rows."""
    if not evidence or evidence.get("request") is None:
        return {}
    messages = evidence.get("messages", [])
    return {
        "request": evidence["request"],
        "attempts": evidence["attempts"],
        "conversation_owner_id": evidence.get("conversation_owner_id"),
        "message_ids": [m["id"] for m in messages],
        "answer": next(
            (m["content"] for m in messages if m["role"] == "assistant"), None
        ),
        "citations": evidence.get("citations", []),
    }


def run_s2(
    deps: Deps,
    runtime: Runtime,
    contract: SmokeContract,
    pre: Preflight,
    handles: Mapping[str, Any],
) -> Scenario:
    scenario = Scenario("S2")
    forbidden = ForbiddenProvider()
    recorder: RecordingProvider = handles["recorder"]
    transport: CapturingTransport = handles["transport"]
    try:
        now = deps.clock()
        before = table_counts(deps, runtime, [contract.s1_owner_id], now.date())
        calls_before, requests_before = recorder.calls_made, transport.requests_seen
        stored_before = request_evidence(deps, runtime, handles["request_id"])[
            "request"
        ]
        submission = submit_question(
            deps,
            runtime,
            owner_id=contract.s1_owner_id,
            key=handles["key"],
            question=contract.question,
            provider=forbidden,
            settings=deps.settings_loader(),
            embedder=pre.embedder,
        )
        after = table_counts(deps, runtime, [contract.s1_owner_id], now.date())
        replayed = submission.pipeline
        scenario.checks += [
            Check(
                "registration_reports_succeeded_replay",
                submission.registration.outcome is RegistrationOutcome.SUCCEEDED_REPLAY
                and submission.registration.request_id == handles["request_id"],
                submission.registration.outcome.value,
            ),
            Check(
                "pipeline_replays_stored_result",
                replayed is not None
                and replayed.outcome is PipelineOutcome.REPLAYED_SUCCESS
                and replayed.request is not None
                and stored_before is not None
                and (
                    replayed.request.conversation_id,
                    replayed.request.user_message_id,
                    replayed.request.assistant_message_id,
                )
                == (
                    stored_before["conversation_id"],
                    stored_before["user_message_id"],
                    stored_before["assistant_message_id"],
                ),
                "" if replayed is None else replayed.outcome.value,
            ),
            Check(
                "no_provider_call",
                forbidden.calls == 0
                and recorder.calls_made == calls_before
                and transport.requests_seen == requests_before,
                f"forbidden {forbidden.calls}, paid provider {recorder.calls_made}, http {transport.requests_seen}",
            ),
            Check(
                "no_new_rows_attempts_or_reservation",
                before == after,
                "table counts and usage identical",
            ),
        ]
        _finalise(scenario)
    except Exception as exc:  # noqa: BLE001
        _error(scenario, exc)
    return scenario


def run_s3(
    deps: Deps, runtime: Runtime, contract: SmokeContract, pre: Preflight
) -> Scenario:
    scenario = Scenario("S3")
    forbidden = ForbiddenProvider()
    try:
        now = deps.clock()
        before = table_counts(deps, runtime, [contract.s3_owner_id], now.date())
        key = deps.key_factory("s3")
        submission = submit_question(
            deps,
            runtime,
            owner_id=contract.s3_owner_id,
            key=key,
            question=contract.question,
            provider=forbidden,
            settings=deps.settings_loader(),
            embedder=pre.embedder,
        )
        after = table_counts(deps, runtime, [contract.s3_owner_id], now.date())
        result = submission.pipeline
        evidence = request_evidence(deps, runtime, submission.registration.request_id)
        request = evidence["request"]
        delta = {k: after[k] - before[k] for k in before if k != "usage"}
        scenario.checks += [
            Check(
                "pipeline_failed_with_no_context",
                result is not None
                and result.outcome is PipelineOutcome.FAILED
                and result.error_code == codes.NO_CONTEXT,
                "" if result is None else f"{result.outcome.value} {result.error_code}",
            ),
            Check(
                "request_failed_no_context",
                request is not None
                and request["status"] == "failed"
                and request["error_code"] == codes.NO_CONTEXT,
            ),
            Check(
                "no_attempt_created",
                evidence["attempts"] == [] and delta["chat_request_attempts"] == 0,
            ),
            Check(
                "no_reservation",
                after["usage"] == before["usage"],
                f"usage {after['usage']}",
            ),
            Check(
                "only_the_request_row_was_added",
                delta
                == {
                    "chat_requests": 1,
                    "chat_request_attempts": 0,
                    "conversations": 0,
                    "messages": 0,
                    "message_citations": 0,
                },
                json.dumps(delta, sort_keys=True),
            ),
            Check("no_provider_call", forbidden.calls == 0, str(forbidden.calls)),
        ]
        scenario.detail["request_id"] = submission.registration.request_id
        _finalise(scenario)
    except Exception as exc:  # noqa: BLE001
        _error(scenario, exc)
    return scenario


_S4_CASES = (
    ("blank", "   ", QuestionProblem.BLANK),
    ("too_long_2001", "a" * 2001, QuestionProblem.TOO_LONG),
    ("contains_nul", "abc\x00def", QuestionProblem.CONTAINS_NUL),
)


def run_s4(
    deps: Deps, runtime: Runtime, contract: SmokeContract, pre: Preflight
) -> Scenario:
    scenario = Scenario("S4")
    forbidden = ForbiddenProvider()
    try:
        now = deps.clock()
        owners = [contract.s1_owner_id, contract.s3_owner_id]
        before = table_counts(deps, runtime, owners, now.date())
        for label, question, problem in _S4_CASES:
            try:
                submit_question(
                    deps,
                    runtime,
                    owner_id=contract.s1_owner_id,
                    key=deps.key_factory("s4"),
                    question=question,
                    provider=forbidden,
                    settings=deps.settings_loader(),
                    embedder=pre.embedder,
                )
                scenario.checks.append(
                    Check(
                        f"{label}_refused_before_registration",
                        False,
                        "it was not refused",
                    )
                )
            except QuestionValidationError as exc:
                scenario.checks.append(
                    Check(
                        f"{label}_refused_before_registration",
                        exc.problem is problem,
                        exc.problem.value,
                    )
                )
        after = table_counts(deps, runtime, owners, now.date())
        scenario.checks += [
            Check(
                "no_request_attempt_or_reservation_created",
                before == after,
                "table counts and usage identical",
            ),
            Check("no_provider_call", forbidden.calls == 0, str(forbidden.calls)),
        ]
        _finalise(scenario)
    except Exception as exc:  # noqa: BLE001
        _error(scenario, exc)
    return scenario


# ---------------------------------------------------------------------------------------------
# the run
# ---------------------------------------------------------------------------------------------


def _preflight_scenario(pre: Preflight) -> Scenario:
    scenario = Scenario("S0", checks=list(pre.checks))
    scenario.status = "PASS" if pre.ok else "FAIL"
    scenario.detail = {"failed_stage": pre.failed_stage, "facts": pre.facts}
    return scenario


def _base_report(
    mode: str, contract: SmokeContract, deps: Deps, repo_root: Path, started: datetime
) -> dict[str, Any]:
    return {
        "schema_version": SCHEMA_VERSION,
        "tool": "chat_smoke_cli",
        "mode": mode,
        "started_utc": started.isoformat(),
        "finished_utc": None,
        "git": deps.git_reader(repo_root),
        "code_sha256": deps.code_hasher(repo_root),
        "database": {
            "name": contract.database,
            "port": contract.port,
            "expected_migration_head": contract.migration_head,
        },
        "embedding": {
            "id": contract.embedding_id,
            "pinned_revision": contract.embedding_id.split("@", 1)[1],
        },
        "owners": {"s1": contract.s1_owner_id, "s3": contract.s3_owner_id},
        "s1_document": {
            "id": contract.s1_document_id,
            "filename": contract.s1_filename,
        },
        "question": contract.question,
        "paid_call_cap": contract.max_paid_calls,
        "scenarios": {},
        "overall": "IN_PROGRESS",
    }


def _overall(live: bool, scenarios: Mapping[str, Scenario]) -> str:
    if not live:
        return (
            "PREFLIGHT_PASSED"
            if scenarios["S0"].status == "PASS"
            else "PREFLIGHT_FAILED"
        )
    if any(s.status == "UNCERTAIN" for s in scenarios.values()):
        return "UNCERTAIN"
    return "PASS" if all(s.status == "PASS" for s in scenarios.values()) else "FAIL"


def _exit_code(overall: str) -> int:
    return {
        "PASS": EXIT_OK,
        "PREFLIGHT_PASSED": EXIT_OK,
        "UNCERTAIN": EXIT_UNCERTAIN,
    }.get(overall, EXIT_FAILURE)


def _print_summary(report: Mapping[str, Any], path: Path, out: TextIO) -> None:
    print(f"overall: {report['overall']}", file=out)
    for name, scenario in report["scenarios"].items():
        failed = [
            c["name"] for c in scenario["checks"] if c["required"] and not c["ok"]
        ]
        print(
            f"  {name}: {scenario['status']}"
            + (f"  failed: {', '.join(failed)}" if failed else ""),
            file=out,
        )
    call = report["scenarios"].get("S1", {}).get("provider_call")
    if call:
        usage = call.get("result") or {}
        print(
            f"  provider calls: {call['calls_made']}  http: {call['http_requests_seen']}  latency_ms: "
            f"{call['provider_latency_ms']}  prompt/completion tokens: {usage.get('prompt_tokens')}/{usage.get('completion_tokens')}",
            file=out,
        )
    print(f"report: {path}", file=out)


def run_smoke(
    args: argparse.Namespace,
    deps: Deps,
    contract: SmokeContract,
    *,
    environ: Mapping[str, str],
    cwd: Path,
    repo_root: Path,
    out: TextIO,
    err: TextIO,
) -> int:
    # 1. the evidence file, before anything else is read; created exclusively
    folder = check_out_dir(args.out_dir, repo_root, err)
    if folder is None:
        return EXIT_REFUSED
    started = deps.clock()
    mode = "live" if args.execute_live else "preflight"
    created = create_report_file(folder, mode, started.strftime("%Y%m%dT%H%M%SZ"), err)
    if created is None:
        return EXIT_REFUSED
    path, handle = created
    report: dict[str, Any] = {"overall": "IN_PROGRESS", "scenarios": {}}
    secret_values: list[str] = []
    scenarios: dict[str, Scenario] = {}
    try:
        report.update(_base_report(mode, contract, deps, repo_root, started))
        pre = run_preflight_stage(
            contract, args.database, deps, environ=environ, cwd=cwd, repo_root=repo_root
        )
        if pre.settings is not None:
            secret_values.append(pre.settings.groq_api_key.get_secret_value())
            report["chat"] = {
                "model": pre.settings.model,
                "daily_token_limit": pre.settings.daily_token_limit,
            }
        if pre.runtime is not None:
            try:
                password = make_url(pre.runtime.database_url).password
            except Exception:  # noqa: BLE001
                password = None
            if password:
                secret_values.append(password)
        scenarios["S0"] = _preflight_scenario(pre)
        if not pre.ok:
            report["overall"] = (
                "REFUSED"
                if pre.failed_stage == "static"
                else ("FAIL" if args.execute_live else "PREFLIGHT_FAILED")
            )
        elif args.execute_live:
            runtime = pre.runtime
            assert runtime is not None
            s1, handles = run_s1(deps, runtime, contract, pre)
            scenarios["S1"] = s1
            if (
                s1.status == "UNCERTAIN"
                or handles.get("request_id") is None
                or s1.status == "ERROR"
            ):
                for name in ("S2", "S3", "S4"):
                    scenarios[name] = Scenario(
                        name,
                        status="SKIPPED",
                        detail={"reason": "S1 did not end in a final state"},
                    )
            else:
                request_final = (
                    s1.detail.get("evidence", {}).get("request") or {}
                ).get("status") in ("succeeded", "failed")
                if s1.status == "PASS" and request_final:
                    scenarios["S2"] = run_s2(deps, runtime, contract, pre, handles)
                else:
                    scenarios["S2"] = Scenario(
                        "S2", status="SKIPPED", detail={"reason": "S1 did not succeed"}
                    )
                scenarios["S3"] = run_s3(deps, runtime, contract, pre)
                scenarios["S4"] = run_s4(deps, runtime, contract, pre)
        if report["overall"] == "IN_PROGRESS":
            report["overall"] = _overall(args.execute_live, scenarios)
    except BaseException as exc:
        report["overall"] = (
            "INTERRUPTED" if isinstance(exc, KeyboardInterrupt) else "ABORTED"
        )
        report["abort_exception_class"] = type(exc).__name__
        s1 = scenarios.get("S1")
        if (
            s1 is not None
            and s1.detail.get("provider_call", {}).get("calls_made", 0) >= 1
            and s1.status != "PASS"
        ):
            report["overall"] = "UNCERTAIN"
        if not isinstance(exc, Exception) and not isinstance(exc, KeyboardInterrupt):
            raise
    finally:
        report["scenarios"] = {name: s.as_dict() for name, s in scenarios.items()}
        report["finished_utc"] = deps.clock().isoformat()
        finish_report(handle, report, secret_values)
    _print_summary(report, path, out)
    return (
        _exit_code(report["overall"])
        if report["overall"] != "REFUSED"
        else EXIT_REFUSED
    )


def main(
    argv: Sequence[str] | None = None,
    *,
    deps: Deps | None = None,
    contract: SmokeContract = DEFAULT_CONTRACT,
    environ: MutableMapping[str, str] | None = None,
    cwd: Path | None = None,
    repo_root: Path | None = None,
    stdout: TextIO | None = None,
    stderr: TextIO | None = None,
) -> int:
    """Run the command line and return its exit code. The keyword arguments exist for tests."""
    out = stdout if stdout is not None else sys.stdout
    err = stderr if stderr is not None else sys.stderr
    try:
        args = build_parser().parse_args(argv)
    except SystemExit as exit_request:
        code = exit_request.code
        if code is None:
            return EXIT_OK
        return code if isinstance(code, int) else EXIT_REFUSED
    try:
        return run_smoke(
            args,
            deps or default_deps(),
            contract,
            environ=os.environ if environ is None else environ,
            cwd=Path.cwd().resolve() if cwd is None else cwd,
            repo_root=default_repo_root() if repo_root is None else repo_root,
            out=out,
            err=err,
        )
    except KeyboardInterrupt:
        print("Interrupted. See the report file for what was recorded.", file=err)
        return 130
    except Exception as exc:  # noqa: BLE001 - only the class name is ever shown
        print(f"Unexpected error ({_ascii(type(exc).__name__)}).", file=err)
        return EXIT_FAILURE
