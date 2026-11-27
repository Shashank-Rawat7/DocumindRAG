"""C11 runner preparation: runtime identity hashes, ``Question`` -> ``EvalQuestion``, and the driver factory.

This is preparation only. It is not the live runner: it opens no database, creates no provider and reads no dataset
file. The only files it reads are the source files named in ``C11_RUNTIME_MODULES`` and ``C11_RUNTIME_ARTIFACTS``.

``collect_runtime_identity``   hashes those files with the E2 method (CRLF/CR normalised to LF, SHA-256), combines them
                               with ``combine_module_hashes`` and reports the classifier metadata. It refuses a pattern
                               table on disk that differs from the one the classifier loaded.
``to_eval_questions``          maps already-validated dev ``Question`` objects to the driver's ``EvalQuestion`` in the
                               given (file) order. It reads only the id, split, answerable flag, text and query
                               language; no gold label, evidence unit or note.
``build_run_driver``           the ``RunDriver`` with the real classifier (``rag_abstention.annotate``) fixed in place.

Errors carry a code and the question id at most, never a question text.
"""
from __future__ import annotations

import hashlib
import importlib.util
import json
import sys
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from app.core.chat_config import MAX_REQUEST_RESERVATION
from app.rag.evaluation import rag_abstention
from app.rag.evaluation.rag_capture import (
    HOST_PATHS,
    PROVIDER_CALL_CAP,
    PathOps,
    resolved_inside,
    same_resolved_file,
)
from app.rag.evaluation.rag_driver import EvalQuestion, RunDriver
from app.rag.evaluation.rag_report import (
    C11_GATE_FILES,
    C11_RUNTIME_ARTIFACTS,
    C11_RUNTIME_MODULES,
    ModuleHash,
    Section,
    combine_module_hashes,
)
from app.rag.evaluation.rag_run_controls import (
    C11_RUN_TOKEN_BUDGET,
    CIRCUIT_BREAKER_THRESHOLD,
    MIN_CALL_INTERVAL_SECONDS,
    PACING_SECONDS,
)
from app.rag.evaluation.schema import Question

REPO_ROOT = Path(__file__).resolve().parents[3]
DEV_SPLIT = "dev"
# The approved controls (defined in ``rag_run_controls``): 217,152 tokens (48 calls x 4,524), 5 s between questions,
# 14 s between consecutive provider-call starts (retries included), stop after 3 consecutive final provider failures.
# ``build_run_driver`` applies them and refuses to change them.
_FIXED_CONTROLS = ("pacing_seconds", "min_call_interval_seconds", "circuit_breaker_threshold", "token_budget")


class RunPrepError(Exception):
    """Preparation refused. ``code`` is stable; the message never contains a question text."""

    def __init__(self, code: str, detail: str = "") -> None:
        super().__init__(f"{code}: {detail}" if detail else code)
        self.code = code


# ----------------------------------------------------------------------------------------------- runtime identity
@dataclass(frozen=True, slots=True)
class RuntimeIdentity:
    runtime_module_hashes: tuple[ModuleHash, ...]
    code_identity_sha256: str
    classifier_version: str
    pattern_table_sha256: str
    normalization_version: str
    review_status: str  # "draft_ai" until the owner's review is recorded; a live-run preflight must check it

    def identity_fields(self) -> dict[str, Any]:
        """The ``RagRunIdentity`` fields this collector owns (``review_status`` is not an identity field)."""
        return {"runtime_module_hashes": self.runtime_module_hashes, "code_identity_sha256": self.code_identity_sha256,
                "classifier_version": self.classifier_version, "pattern_table_sha256": self.pattern_table_sha256,
                "normalization_version": self.normalization_version}


def _hash_bytes(data: bytes) -> str:
    """The code identity method of ``report.hash_source_bytes`` (a test keeps the two equal)."""
    return hashlib.sha256(data.replace(b"\r\n", b"\n").replace(b"\r", b"\n")).hexdigest()


def _module_file(root: Path, module: str) -> Path:
    base = root / module.replace(".", "/")
    for candidate in (base.with_suffix(".py"), base / "__init__.py"):
        if candidate.is_file():
            return candidate
    raise RunPrepError("RUNTIME_FILE_MISSING", module)


def collect_runtime_identity(root: Path | None = None) -> RuntimeIdentity:
    root = REPO_ROOT if root is None else Path(root)
    hashes: list[ModuleHash] = []
    for module in C11_RUNTIME_MODULES:
        hashes.append(ModuleHash(module, _hash_bytes(_module_file(root, module).read_bytes())))
    table_bytes = b""
    for relative in C11_RUNTIME_ARTIFACTS:
        path = root / relative
        if not path.is_file():
            raise RunPrepError("RUNTIME_FILE_MISSING", relative)
        data = path.read_bytes()
        if relative == rag_abstention.PATTERN_TABLE_PATH.relative_to(REPO_ROOT).as_posix():
            table_bytes = data
        hashes.append(ModuleHash(relative, _hash_bytes(data)))
    # The classifier metadata comes from the loaded classifier; the table on disk must be the one it loaded.
    try:
        on_disk = hashlib.sha256(
            rag_abstention.canonical_table_json(json.loads(table_bytes.decode("utf-8"))).encode("utf-8")).hexdigest()
    except (ValueError, KeyError, TypeError, AttributeError):
        raise RunPrepError("PATTERN_TABLE_UNREADABLE") from None
    if on_disk != rag_abstention.pattern_table_sha256():
        raise RunPrepError("PATTERN_TABLE_MISMATCH", "the table on disk differs from the one the classifier loaded")
    ordered = tuple(hashes)
    return RuntimeIdentity(
        runtime_module_hashes=ordered, code_identity_sha256=combine_module_hashes(ordered),
        classifier_version=rag_abstention.CLASSIFIER_VERSION, pattern_table_sha256=on_disk,
        normalization_version=rag_abstention.NORMALIZATION_VERSION, review_status=rag_abstention.review_status())


# ------------------------------------------------------------------------------------------- binding to execution
IMPORT_UNRESOLVED = "IMPORT_UNRESOLVED"
IMPORT_OUTSIDE_REPO = "IMPORT_OUTSIDE_REPO"
IMPORT_WRONG_FILE = "IMPORT_WRONG_FILE"


def collect_gate_files_sha256(root: Path | None = None) -> str:
    """One digest over the preflight's own files (``C11_GATE_FILES``), by the code identity method: each file is
    CRLF/CR normalised and hashed, and the digests are combined as ``combine_module_hashes`` does (sorted by path).
    The preflight records it; the execution gate recomputes it. These files are not run code, so they are not part of
    ``code_identity_sha256``."""
    base = REPO_ROOT if root is None else Path(root)
    hashes: list[ModuleHash] = []
    for relative in C11_GATE_FILES:
        path = base / relative
        if not path.is_file():
            raise RunPrepError("RUNTIME_FILE_MISSING", relative)
        hashes.append(ModuleHash(relative, _hash_bytes(path.read_bytes())))
    return combine_module_hashes(tuple(hashes))


def origin_problem(origin: object, root: Path, expected_file: Path, ops: PathOps = HOST_PATHS) -> str | None:
    """The stable code for an import origin that is not exactly ``expected_file`` under ``root``, else ``None``.
    Both sides are fully resolved first, so a stale install, a ``PYTHONPATH`` or ``sys.path`` shadow, a sourceless or
    zipped copy, and a same-named file elsewhere in the repository are all refused."""
    if not isinstance(origin, str) or not origin:
        return IMPORT_UNRESOLVED
    if not resolved_inside(origin, root, ops):
        return IMPORT_OUTSIDE_REPO
    return None if same_resolved_file(origin, expected_file, ops) else IMPORT_WRONG_FILE


def loaded_module_origin(name: str) -> str | None:
    """Where ``name`` is imported from, without importing anything and without running any code of the module.

    A loaded module reports its ``__file__`` (and must agree with its spec). A module that is not loaded yet is looked
    up with the import system, which is only allowed to do so when its parent package is already loaded, so no
    shadowing parent can be executed by this check."""
    module = sys.modules.get(name)
    if module is not None:
        located = getattr(module, "__file__", None)
        spec = getattr(module, "__spec__", None)
        declared = getattr(spec, "origin", None)
        return located if declared in (None, located) else None
    parent = name.rpartition(".")[0]
    if parent and parent not in sys.modules:
        return None
    try:
        spec = importlib.util.find_spec(name)
    except (ImportError, ValueError, AttributeError):
        return None
    return None if spec is None else spec.origin


def _module_name(relative: str) -> str:
    return relative.removesuffix(".py").replace("/", ".")


def _origin(origin_of: Callable[[str], str | None], module: str) -> str | None:
    try:
        return origin_of(module)
    except Exception:  # noqa: BLE001 - an import that cannot be examined is an import that cannot be verified
        return None


def check_loaded_imports(root: Path, origin_of: Callable[[str], str | None] = loaded_module_origin,
                         ) -> list[tuple[str, str]]:
    """``(code, module)`` for every C11 runtime module that is missing, shadowed or resolves to another file than its
    own under ``root``, and for every gate module that is already loaded. Never a path, never an exception text."""
    problems: list[tuple[str, str]] = []
    for module in C11_RUNTIME_MODULES:
        try:
            expected = _module_file(root, module)
        except RunPrepError:
            problems.append(("RUNTIME_FILE_MISSING", module))
            continue
        code = origin_problem(_origin(origin_of, module), root, expected)
        if code is not None:
            problems.append((code, module))
    for relative in C11_GATE_FILES:  # the preflight may run in another process: judge it only where it is loaded
        module = _module_name(relative)
        if module in sys.modules:
            code = origin_problem(_origin(origin_of, module), root, root / relative)
            if code is not None:
                problems.append((code, module))
    return problems


class PreflightIdentityGate:
    """Refuses provider execution unless the runtime is still the one the preflight verified.

    ``verify`` has two parts with different lifecycles:
      * ONCE (cached after the first success, because hashing is expensive and the files are the preflight's subject):
          1. the runtime identity re-collected from the files under ``root`` equals ``expected`` (module hashes,
             artifact hashes, classifier metadata, review status);
          2. the digest of the preflight's own files (``collect_gate_files_sha256``) equals ``gate_files_sha256``, the
             one the preflight recorded after checking those files against their committed blobs.
      * EVERY call (never cached): every C11 runtime module, including any loaded since the previous call, resolves
        (in ``sys.modules`` or, if not loaded, to where it would load from) to exactly its own file under ``root``
        (``check_loaded_imports``). Nothing is imported to inspect it. The capture wrapper calls ``verify`` immediately
        before every underlying provider invocation, and the driver before every question it executes, so a runtime
        module shadowed or reloaded from another place after an earlier success stops the very next call.
    The first failure of any check is permanent: every later call raises the same stable code, and the import check
    is not run again. Only the code is raised; the sanitized ``(code, module)`` findings of a refused import check are
    kept on ``findings``. A new process verifies afresh.

    Limits: files and import locations are checked as they are at the moment of the call. That proves the bytes on
    disk (once) and the places modules are loaded from (every call), not that the code already running was loaded from
    those bytes, and a module swapped and restored between two calls is not seen. Running the preflight and the run in
    one fresh process closes most of it.
    """

    def __init__(self, expected: RuntimeIdentity, gate_files_sha256: str, root: Path | None = None,
                 collect: Any = None, collect_gate: Callable[[Path], str] | None = None,
                 origin_of: Callable[[str], str | None] = loaded_module_origin) -> None:
        if not isinstance(expected, RuntimeIdentity):
            raise RunPrepError("PREFLIGHT_IDENTITY_REQUIRED")
        if not isinstance(gate_files_sha256, str) or len(gate_files_sha256) != 64:
            raise RunPrepError("PREFLIGHT_GATE_DIGEST_REQUIRED")
        self._expected = expected
        self._expected_gate = gate_files_sha256
        self._root = REPO_ROOT if root is None else Path(root)
        self._collect = collect_runtime_identity if collect is None else collect
        self._collect_gate = collect_gate_files_sha256 if collect_gate is None else collect_gate
        self._origin_of = origin_of
        self._failure: str | None = None
        self._static_verified = False  # runtime identity and gate files: checked once
        self.findings: tuple[tuple[str, str], ...] = ()

    def _refuse(self, code: str, findings: Sequence[tuple[str, str]] = ()) -> RunPrepError:
        self._failure = code
        self.findings = tuple(findings)
        return RunPrepError(code)

    def verify(self) -> None:
        if self._failure is not None:  # sticky: nothing is re-checked and nothing can un-fail the gate
            raise RunPrepError(self._failure)
        if not self._static_verified:
            try:
                current = self._collect(self._root)
            except Exception:  # noqa: BLE001 - an identity that cannot be collected cannot be verified
                raise self._refuse("IDENTITY_UNVERIFIABLE") from None
            if current != self._expected:
                raise self._refuse("IDENTITY_CHANGED")
            try:
                gate_now = self._collect_gate(self._root)
            except Exception:  # noqa: BLE001 - see above
                raise self._refuse("GATE_FILES_UNVERIFIABLE") from None
            if gate_now != self._expected_gate:
                raise self._refuse("GATE_FILES_CHANGED")
            self._static_verified = True
        try:  # every call, including after earlier successes: modules may have been loaded or replaced since
            problems = check_loaded_imports(self._root, self._origin_of)
        except Exception:  # noqa: BLE001 - see above
            raise self._refuse("IMPORTS_UNVERIFIABLE") from None
        if problems:
            raise self._refuse("IMPORTS_NOT_VERIFIED", problems)


# ---------------------------------------------------------------------------------------------- question mapping
def to_eval_question(question: Question) -> EvalQuestion:
    if not isinstance(question, Question):
        raise RunPrepError("QUESTION_TYPE")
    qid = question.question_id
    if question.split != DEV_SPLIT:
        raise RunPrepError("QUESTION_SPLIT", str(qid))
    if (not isinstance(question.answerable, bool) or not isinstance(question.question, str)
            or not question.question.strip() or not isinstance(question.query_language, str)
            or not question.query_language.strip() or not isinstance(qid, str) or not qid):
        raise RunPrepError("QUESTION_INVALID", str(qid))
    section = Section.ANSWERABLE if question.answerable else Section.UNANSWERABLE
    return EvalQuestion(question_id=qid, section=section, question=question.question,
                        query_language=question.query_language)


def to_eval_questions(questions: Sequence[Question], *, expected_answerable: int | None = None,
                      expected_unanswerable: int | None = None) -> tuple[EvalQuestion, ...]:
    """Dev questions -> driver inputs, in the given order (the dev file order). Duplicate ids are refused."""
    items = tuple(to_eval_question(q) for q in questions)
    if not items:
        raise RunPrepError("QUESTIONS_EMPTY")
    ids = [item.question_id for item in items]
    if len(set(ids)) != len(ids):
        raise RunPrepError("QUESTION_DUPLICATE")
    counts = (sum(i.section is Section.ANSWERABLE for i in items), sum(i.section is Section.UNANSWERABLE for i in items))
    if ((expected_answerable is not None and counts[0] != expected_answerable)
            or (expected_unanswerable is not None and counts[1] != expected_unanswerable)):
        raise RunPrepError("QUESTION_COUNTS", f"answerable={counts[0]} unanswerable={counts[1]}")
    return items


# ------------------------------------------------------------------------------------------------ driver factory
def build_run_driver(*, preflight_identity: RuntimeIdentity, preflight_gate_files_sha256: str,
                     repo_root: Path | None = None, annotate: Any = None, **driver_arguments: Any) -> RunDriver:
    """``RunDriver`` with the real abstention classifier, the approved execution controls and the identity gate.

    ``preflight_identity`` and ``preflight_gate_files_sha256`` are what the preflight verified (the runtime identity and
    the digest of its own files); both are required, and the driver (and its capture wrapper) will refuse to reach the
    provider unless they still hold and every runtime module is imported from its own file under ``repo_root``.

    A different ``annotate``, pacing, call interval, breaker threshold or token budget is refused, not ignored. All other arguments
    go to ``RunDriver`` unchanged, so its guards (scratch database, evidence outside Git, the 48-call cap) apply.
    """
    if annotate is not None:
        raise RunPrepError("ANNOTATOR_FIXED", "the run uses rag_abstention.annotate")
    if "execution_gate" in driver_arguments:
        raise RunPrepError("GATE_FIXED", "the identity gate is built from the preflight identity")
    gate = PreflightIdentityGate(preflight_identity, preflight_gate_files_sha256, repo_root)
    changed = [name for name in _FIXED_CONTROLS if name in driver_arguments]
    if changed:
        raise RunPrepError("CONTROLS_FIXED", ", ".join(changed))
    return RunDriver(annotate=rag_abstention.annotate, pacing_seconds=PACING_SECONDS,
                     min_call_interval_seconds=MIN_CALL_INTERVAL_SECONDS,
                     circuit_breaker_threshold=CIRCUIT_BREAKER_THRESHOLD, token_budget=C11_RUN_TOKEN_BUDGET,
                     execution_gate=gate, **driver_arguments)


__all__ = ["C11_RUN_TOKEN_BUDGET", "CIRCUIT_BREAKER_THRESHOLD", "IMPORT_OUTSIDE_REPO", "IMPORT_UNRESOLVED",
           "IMPORT_WRONG_FILE", "MAX_REQUEST_RESERVATION", "MIN_CALL_INTERVAL_SECONDS", "PACING_SECONDS", "PROVIDER_CALL_CAP",
           "PreflightIdentityGate", "RunPrepError", "RuntimeIdentity", "build_run_driver", "check_loaded_imports",
           "collect_gate_files_sha256", "collect_runtime_identity", "loaded_module_origin", "origin_problem",
           "to_eval_question", "to_eval_questions"]
