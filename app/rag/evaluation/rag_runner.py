"""C11 runner entrypoint: wires the existing gates, controls and driver; adds no check of its own to them.

Order (each step must succeed before the next; the first failure refuses the run with a stable code):

 1. arguments, including an explicit ``--corpus-state`` (v3 or v4; no default) that must match the code's chunker;
 2. chat settings and the tracing guard (``deps.load_settings``);
 3. the pinned expectations file (``rag_preflight.load_expectations``);
 4. the dev inputs (``load_dev_inputs``) and their question counts (26 answerable, 10 unanswerable);
 5. the scratch database access and the embedder (read only; opened only now);
 6. the preflight (``run_preflight``): refused unless ``live_run_allowed``. No provider and no driver exists before;
 7. the provider, then the driver through ``build_run_driver`` (approved controls, identity gate);
 8. ``RunDriver.run``; the driver is always closed.

Every external collaborator is a field of ``RunnerDeps`` so tests inject fakes; ``real_deps()`` imports the heavy
modules lazily and is never called by the tests. Findings and refusals are codes and locations, never values.
"""

from __future__ import annotations

import json
import re
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

EXIT_COMPLETED = 0
EXIT_EARLY_STOP = 1
EXIT_REFUSED = 2
EXIT_ERROR = 3  # an unexpected failure after the provider may have been reached: treat any call as possibly billed

CORPUS_STATE_CHUNKER = {"v3": "c2.1-v3", "v4": "c2.1-v4"}
EXPECTED_ANSWERABLE = 26
EXPECTED_UNANSWERABLE = 10
_RUN_ID = re.compile(r"[A-Za-z0-9][A-Za-z0-9._-]{0,63}")


class RunnerRefused(Exception):
    """A run that must not start. ``code`` is stable and never contains a value read from an input."""

    def __init__(self, code: str, detail: str = "") -> None:
        super().__init__(code)
        self.code = code
        self.detail = detail


@dataclass(frozen=True, slots=True)
class RunnerArgs:
    repo_root: Path
    expectations_path: str
    expectations_sha256: str
    corpus_state: str | None
    dev_path: Path
    corpus_dir: Path
    evidence_dir: Path
    backup_path: Path
    owner_id: int
    run_id: str


@dataclass(slots=True)
class ScratchAccess:
    """What the scratch database provides. ``run_query`` (read only, REPEATABLE READ) feeds the preflight snapshot;
    ``session_factory`` is the driver's; ``corpus_keys`` maps document id -> corpus key (verified against the manifest)."""

    database_url: str
    run_query: Callable[[str], list[dict]] | None
    session_factory: Callable[[], Any]
    corpus_keys: Callable[[Any], Mapping[int, str]]
    close: Callable[[], None] = lambda: None


@dataclass(frozen=True, slots=True)
class RunnerDeps:
    load_settings: Callable[[], Any]
    load_expectations: Callable[[object, str, Path], Any]
    load_inputs: Callable[[Path, Path], Any]
    open_scratch: Callable[[RunnerArgs, Any, Any], ScratchAccess]  # (args, settings, dev inputs)
    make_embedder: Callable[[], Any]
    embedder_signature: Callable[[Any], str | None]
    make_git: Callable[[Path], Any]
    make_provider: Callable[[Any], Any]
    preflight: Callable[..., Any]
    build_driver: Callable[..., Any]
    to_questions: Callable[..., Sequence[Any]]
    chunker_version: Callable[[], str]
    extra: Mapping[str, Any] = field(default_factory=dict)


@dataclass(frozen=True, slots=True)
class RunnerResult:
    exit_code: int
    code: str  # "completed", the driver's stop reason, or a refusal code
    driver_result: Any = None
    findings: tuple[tuple[str, str], ...] = ()


def _refuse(code: str, findings: tuple[tuple[str, str], ...] = ()) -> RunnerResult:
    return RunnerResult(EXIT_REFUSED, code, None, findings)


def _error_detail(error: BaseException) -> str:
    """A stable code if the error carries one (``RunPrepError.code``), else only the class name: never the message."""
    code = getattr(error, "code", None)
    return code if type(code) is str and re.fullmatch(r"[A-Z0-9_@.-]{1,64}", code) else type(error).__name__


def canonical_embedder_signature(embedder: Any) -> str:
    """The embedder's own signature: canonical JSON of ``Embedder.signature_fields()``.

    This is exactly the ``"embedder"`` component that ``indexing.build_signature`` embeds in every document's
    ``indexed_signature`` (same canonicalisation), so it is the embedder part of that string and NOT the whole of it.
    It loads the pinned model from local files only (``local_files_only=True``); it generates no embedding."""
    return json.dumps(embedder.signature_fields(), sort_keys=True, separators=(",", ":"), ensure_ascii=True,
                      allow_nan=False)


def validate_args(args: RunnerArgs, chunker_version: str) -> None:
    if not isinstance(args, RunnerArgs):
        raise RunnerRefused("ARGS_TYPE")
    if args.corpus_state not in CORPUS_STATE_CHUNKER:  # None (unresolved V3 vs V4) fails closed here
        raise RunnerRefused("CORPUS_STATE_UNRESOLVED")
    if CORPUS_STATE_CHUNKER[args.corpus_state] != chunker_version:
        raise RunnerRefused("CORPUS_STATE_MISMATCH")
    if not isinstance(args.run_id, str) or not _RUN_ID.fullmatch(args.run_id):
        raise RunnerRefused("RUN_ID_INVALID")
    if type(args.owner_id) is not int or args.owner_id < 1:
        raise RunnerRefused("OWNER_INVALID")


def run_c11(args: RunnerArgs, deps: RunnerDeps) -> RunnerResult:
    """Execute the C11 run if, and only if, every gate passes. Never raises for a refusal: it returns it."""
    scratch: ScratchAccess | None = None
    driver = None
    provider = None
    try:
        validate_args(args, deps.chunker_version())
        try:
            settings = deps.load_settings()
        except Exception:  # noqa: BLE001 - the message may name a variable or a key
            raise RunnerRefused("SETTINGS_REFUSED") from None
        # CP3.1: C11 measures document answers only; refuse before any input or database work.
        if getattr(settings, "general_answers_enabled", False) is not False:
            raise RunnerRefused("GENERAL_ANSWERS_ENABLED")
        # CP6.2: likewise for hybrid answers, which send a different prompt.
        if getattr(settings, "hybrid_answers_enabled", False) is not False:
            raise RunnerRefused("HYBRID_ANSWERS_ENABLED")
        try:
            expectations = deps.load_expectations(args.expectations_path, args.expectations_sha256, args.repo_root)
        except Exception as error:  # noqa: BLE001
            raise RunnerRefused("EXPECTATIONS_REFUSED", str(getattr(error, "code", ""))) from None
        try:
            inputs = deps.load_inputs(args.dev_path, args.corpus_dir)
            questions = tuple(deps.to_questions(
                inputs.questions, expected_answerable=EXPECTED_ANSWERABLE, expected_unanswerable=EXPECTED_UNANSWERABLE))
        except Exception as error:  # noqa: BLE001
            raise RunnerRefused("INPUTS_REFUSED", str(getattr(error, "code", ""))) from None
        try:
            scratch = deps.open_scratch(args, settings, inputs)
            embedder = deps.make_embedder()
            signature = deps.embedder_signature(embedder)
        except Exception:  # noqa: BLE001
            raise RunnerRefused("SCRATCH_REFUSED") from None
        from app.rag.evaluation.rag_preflight import PreflightInputs  # noqa: PLC0415 - heavy, lazy

        try:
            report = deps.preflight(PreflightInputs(
                repo_root=args.repo_root, expectations=expectations, model=settings.model,
                daily_token_limit=settings.daily_token_limit, database_url=scratch.database_url,
                evidence_directory=args.evidence_dir, backup_path=args.backup_path,
                git=deps.make_git(args.repo_root), run_query=scratch.run_query, embedder_signature=signature))
        except Exception as error:  # noqa: BLE001 - the preflight guards its own checks; this is the last resort
            raise RunnerRefused("PREFLIGHT_ERROR", type(error).__name__) from None
        if not report.live_run_allowed or report.runtime_identity is None or not report.gate_files_sha256:
            return _refuse("PREFLIGHT_REFUSED", tuple((f.code, f.location) for f in report.findings)
                           + tuple(("DEFERRED", name) for name in report.deferred))
        try:
            keys = scratch.corpus_keys(inputs)
            provider = deps.make_provider(settings)
        except Exception:  # noqa: BLE001
            raise RunnerRefused("PROVIDER_OR_CORPUS_REFUSED") from None  # a provider built before the failure is closed below
        try:
            driver = deps.build_driver(
                preflight_identity=report.runtime_identity, preflight_gate_files_sha256=report.gate_files_sha256,
                repo_root=args.repo_root, session_factory=scratch.session_factory, owner_id=args.owner_id,
                inner_provider=provider, embedder=embedder, settings=settings, evidence_dir=args.evidence_dir,
                run_id=args.run_id, corpus_keys=keys)
        except Exception as error:  # noqa: BLE001 - e.g. RunPrepError (its code is stable) or a driver guard
            raise RunnerRefused("DRIVER_REFUSED", _error_detail(error)) from None
        try:
            result = driver.run(questions)
        except Exception as error:  # noqa: BLE001 - the provider may already have been called
            return RunnerResult(EXIT_ERROR, "RUN_ERROR", None, (("DETAIL", _error_detail(error)),))
        code = result.stop_reason
        return RunnerResult(EXIT_COMPLETED if code == "completed" else EXIT_EARLY_STOP, code, result)
    except RunnerRefused as refusal:
        return _refuse(refusal.code, (("DETAIL", refusal.detail),) if refusal.detail else ())
    finally:
        for closer in (getattr(driver, "close", None), getattr(provider, "close", None), getattr(scratch, "close", None)):
            if closer is not None:
                try:
                    closer()
                except Exception:  # noqa: BLE001, S110
                    pass


# ------------------------------------------------------------------------------------------------------ real wiring
def real_deps() -> RunnerDeps:  # pragma: no cover - touches the real database, embedder and provider; never run offline
    """The production factories. Everything heavy is imported here or inside the closures, never at module import.

    ``embedder_signature`` is ``canonical_embedder_signature``; the documents' ``indexed_signature`` values are
    compared separately by the preflight (``indexed_signatures``)."""
    from app.core.chat_readiness import get_ready_chat_settings
    from app.rag.chunking import CHUNKER_VERSION
    from app.rag.evaluation import rag_preflight as pf
    from app.rag.evaluation import rag_run_prep as prep
    from app.rag.evaluation.runner_inputs import load_dev_inputs

    def open_scratch(args: RunnerArgs, settings: Any, inputs: Any) -> ScratchAccess:
        from sqlalchemy import create_engine
        from sqlalchemy.orm import Session

        from app.core.config import settings as app_settings
        from app.models import conversation as _conversation  # noqa: F401 - ``Message`` names ``Conversation``; the web app registers it via ``app.main``
        from app.rag import corpus_ingest as ci
        from app.rag.evaluation import pool, pool_db

        url = app_settings.database_url
        engine = create_engine(url)

        def run_query(sql: str) -> list[dict]:
            with engine.connect() as connection:
                connection = connection.execution_options(isolation_level="REPEATABLE READ", postgresql_readonly=True)
                try:
                    return [dict(row) for row in connection.exec_driver_sql(sql).mappings().all()]
                finally:
                    connection.rollback()

        def corpus_keys(dev: Any) -> Mapping[int, str]:
            files = ci.load_corpus(args.corpus_dir / "manifest.json", args.corpus_dir).files
            with pool_db.read_only_session(engine, upload_root=args.corpus_dir) as session:
                facts = pool_db.documents_from_rows(session.document_rows(files))
            mapped = pool.map_documents(
                dev.manifest, facts.documents, owner_id=args.owner_id,
                embedding_id=f"{app_settings.embedding_model_id}@{app_settings.embedding_model_revision}",
                expected_filenames={f.corpus_key: f.filename for f in files})
            return dict(mapped.key_by_id)

        return ScratchAccess(str(url), run_query, lambda: Session(engine), corpus_keys, engine.dispose)

    def make_embedder() -> Any:
        from app.rag.embedder import get_embedder

        return get_embedder()

    def make_provider(settings: Any) -> Any:
        from app.rag.chat_provider_groq import GroqChatProvider

        provider = GroqChatProvider(settings)
        retries = getattr(getattr(provider, "_client", None), "max_retries", None)
        if type(retries) is not int or retries != 0:
            provider.close()
            raise RunnerRefused("PROVIDER_RETRIES")
        return provider

    return RunnerDeps(
        load_settings=get_ready_chat_settings, load_expectations=pf.load_expectations, load_inputs=load_dev_inputs,
        open_scratch=open_scratch, make_embedder=make_embedder, embedder_signature=canonical_embedder_signature,
        make_git=pf.make_git_runner, make_provider=make_provider, preflight=pf.run_preflight,
        build_driver=prep.build_run_driver, to_questions=prep.to_eval_questions, chunker_version=lambda: CHUNKER_VERSION)


def main(argv: Sequence[str] | None = None) -> int:  # pragma: no cover - thin CLI shell
    import argparse

    parser = argparse.ArgumentParser(description="C11 V1 baseline runner (refuses unless every gate passes)")
    parser.add_argument("--repo-root", type=Path, required=True)
    parser.add_argument("--expectations", required=True)
    parser.add_argument("--expectations-sha256", required=True)
    parser.add_argument("--corpus-state", choices=sorted(CORPUS_STATE_CHUNKER), default=None)
    parser.add_argument("--dev-path", type=Path, required=True)
    parser.add_argument("--corpus-dir", type=Path, required=True)
    parser.add_argument("--evidence-dir", type=Path, required=True)
    parser.add_argument("--backup-path", type=Path, required=True)
    parser.add_argument("--owner-id", type=int, required=True)
    parser.add_argument("--run-id", required=True)
    given = parser.parse_args(argv)
    outcome = run_c11(RunnerArgs(
        given.repo_root, given.expectations, given.expectations_sha256, given.corpus_state, given.dev_path,
        given.corpus_dir, given.evidence_dir, given.backup_path, given.owner_id, given.run_id), real_deps())
    print(f"c11 runner: {outcome.code}")
    for code, location in outcome.findings:
        print(f"  {code} {location}".rstrip())
    return outcome.exit_code


__all__ = ["EXIT_ERROR", "RunnerArgs", "RunnerDeps", "RunnerRefused", "RunnerResult", "ScratchAccess", "canonical_embedder_signature", "main", "real_deps", "run_c11",
           "validate_args"]


if __name__ == "__main__":  # pragma: no cover - the module is the entrypoint: `python -m app.rag.evaluation.rag_runner`
    raise SystemExit(main())
