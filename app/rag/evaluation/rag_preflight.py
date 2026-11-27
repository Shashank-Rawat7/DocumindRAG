"""C11 preflight: is this machine, repository and database state safe and reproducible for a V1 baseline run?

This module decides nothing about the run itself and starts nothing. It checks, and it reports findings. Every check
is a function of injected collaborators (a Git runner, a file reader, the dataset loaders, a read-only query function),
so the tests run offline. Nothing here stages, commits, restores, creates or modifies anything: Git is used only
through read commands, files are only read, and the database is reached only through ``guard_read_only`` (an
allow-list of the SELECT statements of ``snapshot``) when a caller supplies a query function.

Findings carry a stable ``code`` and a schema-defined ``location`` (a repository path, a table name, a field name).
They never carry a question, a gold label, document text, a snapshot row, a key or a URL.

Checks
  git_identity        HEAD equals the expected commit; every C11 runtime module and artifact is tracked, identical in
                      the index and in HEAD, and byte-identical (CRLF normalised) to its committed blob in the working
                      tree; the code identity recomputed from the committed blobs equals the working identity.
                      Unrelated repository files are never examined.
  import_locations    every C11 runtime module resolves to the expected file under ``repo_root`` (no stale install, no
                      ``PYTHONPATH`` or ``sys.path`` shadowing, no sourceless or zipped copy). The execution gate applies
                      the same rule again, to ``sys.modules``, right before the first provider call.
  environment         the Python version and the versions of the relevant dependencies are recorded.
  dataset             ``load_freeze_binding`` + ``load_dev_inputs``: pinned freeze record, dataset version, hashes,
                      counts, label binding; the loaders must agree.
  runtime_config      model, daily quota and system-prompt hash against the approved expectations; every approved
                      constant (budgets, timeout, lease, cap, seed, resamples, confidence, pacing, call interval, breaker, 217,152).
  scratch_database    the name is not the application database and is the expected one; a snapshot read through the
                      guarded read-only query function matches the approved fingerprint, row counts and signatures.
  evidence_directory  absolute and canonical (``rag_capture.clean_absolute``: resolving it changes nothing but case, so a
                      link, junction, 8.3 short name, ``subst`` or mapped drive, or extended-length prefix is refused),
                      outside the repository and any Git working tree, and absent or empty (another run's evidence is
                      never reused or overwritten).
  backup              a regular file outside the repository whose size and SHA-256 equal the recorded values.
  classifier_review   the pattern table is explicitly ``reviewed_approved`` and its hash equals the approved hash.

The withheld dataset files are deliberately NOT checked here, by Git or by any other means: the preflight neither
names nor queries them. The report records that as ``withheld_files_check = "not_performed"``, never as a pass.

The preflight's own files (``GATE_FILES``) are bound by one digest, ``gate_files_sha256``: computed from their committed
blobs (the git check proves the working files equal them) and re-computed from disk by the execution gate.

Identity is assembled from three separate sources (``build_identity_fields``): the preflight facts (code, dataset,
environment, configuration, classifier), the runner (``RunnerMetadata``: run id, start time) and the end of the run
(``PostRunMetadata``: finish time, corpus fingerprint after). Before the first provider call the driver re-collects the
runtime identity and compares it with the preflight's (``rag_run_prep.PreflightIdentityGate``).

A check that cannot run offline is listed in ``deferred`` and is never reported as passed. ``live_run_allowed`` is
true only when there is no finding and nothing is deferred.
"""
from __future__ import annotations

import hashlib
import hmac
import importlib.metadata
import importlib.util
import json
import os
import platform
import re
import subprocess
import sys
from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import dataclass, field, fields
from datetime import datetime, timezone
from pathlib import Path
from typing import Any
from urllib.parse import urlsplit

from app.core.chat_config import (
    LEASE_SECONDS,
    MAX_COMPLETION_TOKENS,
    MAX_REQUEST_RESERVATION,
    PROMPT_TOKEN_BUDGET,
    PROVIDER_TIMEOUT_SECONDS,
    TOP_K,
)
from app.rag.chat_prompt import SYSTEM_PROMPT
from app.rag.evaluation import snapshot
from app.rag.evaluation.freeze_binding import (
    DATASET_JSON_PATH,
    DEV_PATH,
    MANIFEST_PATH,
    RECORD_PATH,
    load_freeze_binding,
)
from app.rag.evaluation.rag_capture import (
    MAX_CALLS_PER_QUESTION,
    PROVIDER_CALL_CAP,
    EvidenceError,
    clean_absolute,
    ensure_outside_git,
    resolved_inside,
)
from app.rag.evaluation.rag_report import (
    ANSWERABLE_COUNT,
    BOOTSTRAP_RESAMPLES,
    C11_GATE_FILES,
    C11_RUNTIME_ARTIFACTS,
    C11_RUNTIME_MODULES,
    CONFIDENCE_LEVEL,
    DEV_QUESTION_COUNT,
    SCRATCH_FORBIDDEN_DB,
    UNANSWERABLE_COUNT,
    WITHHELD_FILES_NOT_PERFORMED,
    ModuleHash,
    RagRunIdentity,
    combine_module_hashes,
)
from app.rag.evaluation.rag_run_controls import (
    C11_RUN_TOKEN_BUDGET,
    CIRCUIT_BREAKER_THRESHOLD,
    MIN_CALL_INTERVAL_SECONDS,
    PACING_SECONDS,
)
from app.rag.evaluation.report import hash_source_bytes
from app.rag.evaluation.runner_inputs import load_dev_inputs
from app.rag.evaluation.schema import EvaluationDataError

EXPECTATIONS_FORMAT = "c11-preflight-expectations-1"
EXPECTED_DATASET_VERSION = "eval-dataset-v1.0.0"
CORPUS_DIR = "eval/corpus"
REVIEWED_APPROVED = "reviewed_approved"  # the only review status a live run accepts; the table is "draft_ai" today
C11_BOOTSTRAP_SEED = 42
IDEMPOTENCY_KEY_SCHEME = "c11.{run_id}.{question_id}"
# The gate's own files and the dataset gate they rely on (``rag_report.C11_GATE_FILES``). They are not run code, so they
# stay out of the code identity, but they must be committed and unmodified too, and one digest over them
# (``gate_files_sha256``) is recorded here and re-checked by the execution gate: a tampered gate would approve anything.
GATE_FILES = C11_GATE_FILES
# Distributions whose versions are part of the run identity (the runtime imports them; see requirements.txt).
RELEVANT_DISTRIBUTIONS = ("groq", "huggingface-hub", "langgraph", "numpy", "pgvector", "psycopg2-binary", "pydantic",
                          "pydantic-settings", "python-dotenv", "regex", "safetensors", "SQLAlchemy", "tokenizers",
                          "torch", "transformers")
EXPECTATIONS_MAX_BYTES = 1024 * 1024

# Finding codes
GIT_UNAVAILABLE = "GIT_UNAVAILABLE"
GATE_FILES_UNVERIFIED = "GATE_FILES_UNVERIFIED"
GIT_TOPLEVEL_MISMATCH = "GIT_TOPLEVEL_MISMATCH"
GIT_HEAD_UNKNOWN = "GIT_HEAD_UNKNOWN"
GIT_COMMIT_MISMATCH = "GIT_COMMIT_MISMATCH"
EXPECTED_COMMIT_INVALID = "EXPECTED_COMMIT_INVALID"
RUNTIME_FILE_MISSING = "RUNTIME_FILE_MISSING"
RUNTIME_FILE_UNTRACKED = "RUNTIME_FILE_UNTRACKED"
RUNTIME_FILE_CONFLICT = "RUNTIME_FILE_CONFLICT"
RUNTIME_FILE_UNSAFE_MODE = "RUNTIME_FILE_UNSAFE_MODE"
RUNTIME_FILE_NOT_COMMITTED = "RUNTIME_FILE_NOT_COMMITTED"
RUNTIME_FILE_STAGED_CHANGE = "RUNTIME_FILE_STAGED_CHANGE"
RUNTIME_FILE_MODIFIED = "RUNTIME_FILE_MODIFIED"
CODE_IDENTITY_MISMATCH = "CODE_IDENTITY_MISMATCH"
IMPORT_UNRESOLVED = "IMPORT_UNRESOLVED"
IMPORT_OUTSIDE_REPO = "IMPORT_OUTSIDE_REPO"
IMPORT_WRONG_FILE = "IMPORT_WRONG_FILE"
DEPENDENCY_NOT_INSTALLED = "DEPENDENCY_NOT_INSTALLED"
CHECK_FAILED = "CHECK_FAILED"
DATASET_GATE_FAILED = "DATASET_GATE_FAILED"
DATASET_FREEZE_RECORD_MISMATCH = "DATASET_FREEZE_RECORD_MISMATCH"
DATASET_VERSION_MISMATCH = "DATASET_VERSION_MISMATCH"
DATASET_HASH_DISAGREEMENT = "DATASET_HASH_DISAGREEMENT"
DATASET_COUNTS_INVALID = "DATASET_COUNTS_INVALID"
DATASET_MAPPING_FAILED = "DATASET_MAPPING_FAILED"
CONFIG_MISMATCH = "CONFIG_MISMATCH"
CONSTANT_DRIFT = "CONSTANT_DRIFT"
DATABASE_NAME_INVALID = "DATABASE_NAME_INVALID"
DATABASE_IS_APPLICATION_DB = "DATABASE_IS_APPLICATION_DB"
DATABASE_NAME_MISMATCH = "DATABASE_NAME_MISMATCH"
SNAPSHOT_UNREADABLE = "SNAPSHOT_UNREADABLE"
SNAPSHOT_FINGERPRINT_MISMATCH = "SNAPSHOT_FINGERPRINT_MISMATCH"
SNAPSHOT_COUNTS_MISMATCH = "SNAPSHOT_COUNTS_MISMATCH"
SNAPSHOT_SIGNATURE_MISMATCH = "SNAPSHOT_SIGNATURE_MISMATCH"
EMBEDDER_SIGNATURE_MISMATCH = "EMBEDDER_SIGNATURE_MISMATCH"
EVIDENCE_PATH_INVALID = "EVIDENCE_PATH_INVALID"
EVIDENCE_INSIDE_GIT = "EVIDENCE_INSIDE_GIT"
EVIDENCE_NOT_EMPTY = "EVIDENCE_NOT_EMPTY"
BACKUP_PATH_INVALID = "BACKUP_PATH_INVALID"
BACKUP_MISSING = "BACKUP_MISSING"
BACKUP_SIZE_MISMATCH = "BACKUP_SIZE_MISMATCH"
BACKUP_CHECKSUM_MISMATCH = "BACKUP_CHECKSUM_MISMATCH"
CLASSIFIER_NOT_REVIEWED = "CLASSIFIER_NOT_REVIEWED"
CLASSIFIER_HASH_NOT_APPROVED = "CLASSIFIER_HASH_NOT_APPROVED"
EXPECTATIONS_INVALID = "EXPECTATIONS_INVALID"
EXPECTATIONS_PATH_INVALID = "EXPECTATIONS_PATH_INVALID"
EXPECTATIONS_INSIDE_REPO = "EXPECTATIONS_INSIDE_REPO"
EXPECTATIONS_INSIDE_GIT = "EXPECTATIONS_INSIDE_GIT"
EXPECTATIONS_UNREADABLE = "EXPECTATIONS_UNREADABLE"

DEFERRED_SNAPSHOT = "scratch_database_snapshot"
DEFERRED_EMBEDDER = "embedder_signature"

_HEX40 = re.compile(r"[0-9a-f]{40}\Z")
_HEX64 = re.compile(r"[0-9a-f]{64}\Z")
_GIT_TIMEOUT_SECONDS = 30
_CHUNK = 1024 * 1024


class PreflightError(Exception):
    """A malformed input of the preflight itself (not a failed check). Only a stable code; never a value."""

    def __init__(self, code: str) -> None:
        super().__init__(code)
        self.code = code


@dataclass(frozen=True, slots=True)
class Finding:
    code: str
    location: str = ""


@dataclass(frozen=True, slots=True)
class PreflightReport:
    findings: tuple[Finding, ...]
    deferred: tuple[str, ...]
    facts: Mapping[str, Any] = field(default_factory=dict)  # identity-field candidates; never a secret
    runtime_identity: Any = field(default=None, compare=False, repr=False)  # the ``RuntimeIdentity`` the gate compares with

    @property
    def passed(self) -> bool:
        return not self.findings

    @property
    def live_run_allowed(self) -> bool:
        return not self.findings and not self.deferred

    @property
    def gate_files_sha256(self) -> str | None:
        """The digest of the preflight's own files that the execution gate must still find (None if not established)."""
        value = self.facts.get("gate_files_sha256")
        return value if isinstance(value, str) else None


def format_report(report: PreflightReport) -> str:
    lines = [f"preflight: {'PASSED' if report.passed else 'FAILED'}; live run "
             f"{'allowed' if report.live_run_allowed else 'NOT allowed'}"]
    lines += [f"  finding {f.code}" + (f" @ {f.location}" if f.location else "") for f in report.findings]
    lines += [f"  deferred {name}" for name in report.deferred]
    return "\n".join(lines)


# --------------------------------------------------------------------------------------------- expectations (outside Git)
@dataclass(frozen=True, slots=True)
class Expectations:
    """The approved values a run is checked against. Supplied from outside the repository, pinned by its own hash."""

    git_commit: str
    freeze_record_sha256: str
    model: str
    daily_token_limit: int
    system_prompt_sha256: str
    scratch_database_name: str
    snapshot_fingerprint: str
    snapshot_row_counts: Mapping[str, int]
    indexed_signatures: tuple[str, ...]
    embedder_signature: str
    backup_id: str
    backup_sha256: str
    backup_size_bytes: int
    approved_pattern_table_sha256: str


def _no_duplicates(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    result: dict[str, Any] = {}
    for key, value in pairs:
        if key in result:
            raise ValueError("duplicate key")
        result[key] = value
    return result


def _reject_constant(_name: str) -> Any:
    raise ValueError("non-finite number")


def parse_expectations(data: bytes, expected_file_sha256: str) -> Expectations:
    """Strict, closed-schema reading of the expectations file; its own SHA-256 must equal the pinned value."""
    if type(data) is not bytes or not isinstance(expected_file_sha256, str) or not _HEX64.match(expected_file_sha256):
        raise PreflightError(EXPECTATIONS_INVALID)
    if not hmac.compare_digest(hashlib.sha256(data).hexdigest(), expected_file_sha256):
        raise PreflightError(EXPECTATIONS_INVALID)
    try:
        raw = json.loads(data.decode("utf-8"), object_pairs_hook=_no_duplicates, parse_constant=_reject_constant)
        scratch, backup, classifier = raw["scratch_database"], raw["backup"], raw["classifier"]
        if (raw["format"] != EXPECTATIONS_FORMAT or set(raw) != {"format", "git_commit", "freeze_record_sha256",
                                                                 "model", "daily_token_limit", "system_prompt_sha256",
                                                                 "scratch_database", "backup", "classifier"}
                or set(scratch) != {"name", "snapshot_fingerprint", "row_counts", "indexed_signatures",
                                    "embedder_signature"}
                or set(backup) != {"id", "sha256", "size_bytes"} or set(classifier) != {"approved_pattern_table_sha256"}
                or set(scratch["row_counts"]) != set(snapshot.TABLES)):
            raise ValueError("schema")
        result = Expectations(
            git_commit=raw["git_commit"], freeze_record_sha256=raw["freeze_record_sha256"], model=raw["model"],
            daily_token_limit=raw["daily_token_limit"], system_prompt_sha256=raw["system_prompt_sha256"],
            scratch_database_name=scratch["name"], snapshot_fingerprint=scratch["snapshot_fingerprint"],
            snapshot_row_counts=dict(scratch["row_counts"]),
            indexed_signatures=tuple(sorted(scratch["indexed_signatures"])),
            embedder_signature=scratch["embedder_signature"], backup_id=backup["id"], backup_sha256=backup["sha256"],
            backup_size_bytes=backup["size_bytes"],
            approved_pattern_table_sha256=classifier["approved_pattern_table_sha256"])
        ints = (result.daily_token_limit, result.backup_size_bytes, *result.snapshot_row_counts.values())
        hashes = (result.freeze_record_sha256, result.system_prompt_sha256, result.snapshot_fingerprint,
                  result.backup_sha256, result.approved_pattern_table_sha256)
        texts = (result.model, result.scratch_database_name, result.embedder_signature, result.backup_id,
                 *result.indexed_signatures)
        if (not _HEX40.match(result.git_commit) or not all(type(h) is str and _HEX64.match(h) for h in hashes)
                or not all(type(i) is int and not isinstance(i, bool) and i >= 0 for i in ints)
                or not result.indexed_signatures or not all(type(t) is str and t for t in texts)
                or not all(type(s) is str for s in raw["scratch_database"]["indexed_signatures"])):
            raise ValueError("values")
    except (ValueError, KeyError, TypeError, AttributeError, UnicodeDecodeError):
        raise PreflightError(EXPECTATIONS_INVALID) from None
    return result


# ------------------------------------------------------------------------------------------------------------------- Git
@dataclass(frozen=True, slots=True)
class GitResult:
    returncode: int
    stdout: bytes


GitRunner = Callable[[Sequence[str]], GitResult]


def make_git_runner(repo_root: Path) -> GitRunner:
    """Read-only Git: no shell, no ``GIT_*`` variable from the environment, no filesystem monitor, no optional locks."""
    environment = {k: v for k, v in os.environ.items() if not k.upper().startswith("GIT_")}

    def run(arguments: Sequence[str]) -> GitResult:
        done = subprocess.run(
            ["git", "-C", str(repo_root), "--no-optional-locks", "-c", "core.fsmonitor=false", *arguments],
            capture_output=True, timeout=_GIT_TIMEOUT_SECONDS, check=False, shell=False, env=environment)
        return GitResult(done.returncode, done.stdout)

    return run


def _same_directory(reported: str, repo_root: Path) -> bool:
    try:
        return os.path.normcase(os.path.realpath(reported)) == os.path.normcase(os.path.realpath(repo_root))
    except (OSError, ValueError):
        return False


def runtime_files(root: Path) -> tuple[list[tuple[str, str]], list[Finding]]:
    """``(identity name, repository-relative path)`` for every runtime module and artifact, in identity order."""
    found: list[tuple[str, str]] = []
    findings: list[Finding] = []
    for module in C11_RUNTIME_MODULES:
        base = module.replace(".", "/")
        for candidate in (f"{base}.py", f"{base}/__init__.py"):
            if (root / candidate).is_file():
                found.append((module, candidate))
                break
        else:
            findings.append(Finding(RUNTIME_FILE_MISSING, module))
    for artifact in C11_RUNTIME_ARTIFACTS:
        if (root / artifact).is_file():
            found.append((artifact, artifact))
        else:
            findings.append(Finding(RUNTIME_FILE_MISSING, artifact))
    return found, findings


def _entries(output: bytes) -> list[tuple[list[str], str]]:
    """``git ... -z`` records ``<fields>\\t<path>`` as ``(fields, path)``."""
    entries = []
    for record in output.split(b"\0"):
        if record:
            head, _, path = record.decode("utf-8", "surrogateescape").partition("\t")
            entries.append((head.split(" "), path))
    return entries


def check_git_identity(root: Path, git: GitRunner, expected_commit: str, working_identity_sha256: str,
                       read_file: Callable[[Path], bytes] | None = None) -> tuple[list[Finding], dict[str, Any]]:
    """Verify the runtime files against committed Git blobs. Only the runtime files are looked at."""
    read = read_file or (lambda path: path.read_bytes())
    findings: list[Finding] = []
    facts: dict[str, Any] = {}
    if not isinstance(expected_commit, str) or not _HEX40.match(expected_commit):
        return [Finding(EXPECTED_COMMIT_INVALID)], facts
    try:
        top = git(["rev-parse", "--show-toplevel"])
        if top.returncode != 0 or not _same_directory(top.stdout.decode("utf-8", "replace").rstrip("\r\n"), root):
            return [Finding(GIT_TOPLEVEL_MISMATCH)], facts
        head = git(["rev-parse", "--verify", "HEAD^{commit}"])
    except (OSError, subprocess.SubprocessError, ValueError):
        return [Finding(GIT_UNAVAILABLE)], facts
    commit = head.stdout.decode("ascii", "replace").strip()
    if head.returncode != 0 or not _HEX40.match(commit):
        return [Finding(GIT_HEAD_UNKNOWN)], facts
    facts["git_commit"] = commit
    if commit != expected_commit:
        findings.append(Finding(GIT_COMMIT_MISMATCH))

    files, missing = runtime_files(root)
    findings += missing
    gate = [(path, path) for path in GATE_FILES if (root / path).is_file()]
    findings += [Finding(RUNTIME_FILE_MISSING, path) for path in GATE_FILES if not (root / path).is_file()]
    paths = [path for _, path in files + gate]
    try:
        staged = {path: fields for fields, path in _entries(git(["ls-files", "--stage", "-z", "--", *paths]).stdout)}
        committed = {path: fields for fields, path in _entries(git(["ls-tree", "-z", "HEAD", "--", *paths]).stdout)}
    except (OSError, subprocess.SubprocessError, ValueError):
        return [*findings, Finding(GIT_UNAVAILABLE)], facts

    untracked: list[str] = []  # (the gate files are checked in the same loop; only the runtime ones feed the identity)
    modified = staged_change = False
    blobs: dict[str, bytes] = {}
    for name, path in files + gate:
        index = staged.get(path)
        if index is None:
            untracked.append(path)
            findings.append(Finding(RUNTIME_FILE_UNTRACKED, path))
            continue
        mode, index_oid, stage = index[0], index[1], index[2]
        if stage != "0":
            findings.append(Finding(RUNTIME_FILE_CONFLICT, path))
            continue
        if mode not in ("100644", "100755"):
            findings.append(Finding(RUNTIME_FILE_UNSAFE_MODE, path))
            continue
        head_entry = committed.get(path)
        if head_entry is None:
            modified = staged_change = True
            findings.append(Finding(RUNTIME_FILE_NOT_COMMITTED, path))
            continue
        head_oid = head_entry[2]
        if index_oid != head_oid:
            staged_change = True
            findings.append(Finding(RUNTIME_FILE_STAGED_CHANGE, path))
            continue
        blob = git(["cat-file", "blob", head_oid])
        if blob.returncode != 0:
            findings.append(Finding(GIT_UNAVAILABLE, path))
            continue
        blobs[name] = blob.stdout
        try:
            working = read(root / path)
        except OSError:
            findings.append(Finding(RUNTIME_FILE_MISSING, path))
            continue
        if hash_source_bytes(working) != hash_source_bytes(blob.stdout):
            modified = True
            findings.append(Finding(RUNTIME_FILE_MODIFIED, path))
    facts.update(tracked_tree_clean=not modified, index_clean=not staged_change,
                 untracked_runtime_files=tuple(sorted(untracked)))
    if all(path in blobs for path in GATE_FILES):
        # The digest the execution gate must still find on disk: from the committed blobs, which the loop above proved
        # byte-identical (CRLF normalised) to the working files. ``collect_gate_files_sha256`` computes the same value.
        facts["gate_files_sha256"] = combine_module_hashes(tuple(
            ModuleHash(path, hash_source_bytes(blobs[path])) for path in GATE_FILES))
    if all(name in blobs for name, _ in files) and not missing:
        committed_identity = combine_module_hashes(tuple(ModuleHash(name, hash_source_bytes(blobs[name]))
                                                         for name, _ in files))
        if not hmac.compare_digest(committed_identity, working_identity_sha256):
            findings.append(Finding(CODE_IDENTITY_MISMATCH))
        facts["committed_code_identity_sha256"] = committed_identity
    return findings, facts


# -------------------------------------------------------------------------------------------------------------- dataset
def check_dataset(root: Path, expected_freeze_record_sha256: str, *, load_binding: Callable[[Path], Any] = load_freeze_binding,
                  load_inputs: Callable[..., Any] = load_dev_inputs) -> tuple[list[Finding], dict[str, Any]]:
    """The frozen dev inputs, through the existing mechanisms. No error holds a question, label or document text."""
    from app.rag.evaluation.rag_run_prep import RunPrepError, to_eval_questions  # noqa: PLC0415 - heavy, lazy

    try:
        binding = load_binding(root)
        inputs = load_inputs(root / DEV_PATH, root / CORPUS_DIR)
    except EvaluationDataError as exc:
        return [Finding(DATASET_GATE_FAILED, f"{i.code}@{i.location}") for i in exc.issues], {}
    findings: list[Finding] = []
    if not hmac.compare_digest(binding.record_sha256, expected_freeze_record_sha256):
        findings.append(Finding(DATASET_FREEZE_RECORD_MISMATCH))
    if binding.dataset_version != EXPECTED_DATASET_VERSION:
        findings.append(Finding(DATASET_VERSION_MISMATCH))
    if (inputs.dev_dataset_sha256 != binding.dev_label_binding_sha256
            or inputs.manifest_sha256 != binding.canonical_manifest_sha256):
        findings.append(Finding(DATASET_HASH_DISAGREEMENT))
    ids = tuple(q.question_id for q in inputs.questions)
    if (len(ids) != DEV_QUESTION_COUNT or len(set(ids)) != len(ids) or len(inputs.answerable) != ANSWERABLE_COUNT
            or len(inputs.unanswerable) != UNANSWERABLE_COUNT):
        findings.append(Finding(DATASET_COUNTS_INVALID))
    try:
        to_eval_questions(inputs.questions)
    except RunPrepError as exc:
        findings.append(Finding(DATASET_MAPPING_FAILED, exc.code))
    facts = {
        "dataset_version": binding.dataset_version, "freeze_record_sha256": binding.record_sha256,
        "dev_file_sha256": binding.dev_file_sha256, "dataset_json_sha256": binding.dataset_json_sha256,
        "manifest_sha256": binding.manifest_file_sha256, "canonical_manifest_hash": binding.canonical_manifest_sha256,
        "dev_label_binding_hash": binding.dev_label_binding_sha256, "split": "dev", "test_split_read": False,
        "dataset_files_read": tuple(sorted(Path(p).name for p in (RECORD_PATH, DEV_PATH, DATASET_JSON_PATH,
                                                                  MANIFEST_PATH))),
        "question_ids": ids, "answerable_count": len(inputs.answerable), "unanswerable_count": len(inputs.unanswerable)}
    return findings, facts


# ---------------------------------------------------------------------------------------------------- runtime configuration
def approved_constants() -> dict[str, Any]:
    """The constants a run is bound to, as the code defines them right now (a drift test pins their values)."""
    return {
        "top_k": TOP_K, "prompt_token_budget": PROMPT_TOKEN_BUDGET, "max_completion_tokens": MAX_COMPLETION_TOKENS,
        "provider_timeout_seconds": PROVIDER_TIMEOUT_SECONDS, "lease_seconds": LEASE_SECONDS,
        "max_request_reservation": MAX_REQUEST_RESERVATION, "provider_call_cap": PROVIDER_CALL_CAP,
        "max_calls_per_question": MAX_CALLS_PER_QUESTION, "run_token_budget": C11_RUN_TOKEN_BUDGET,
        "pacing_seconds": PACING_SECONDS, "min_call_interval_seconds": MIN_CALL_INTERVAL_SECONDS,
        "circuit_breaker_threshold": CIRCUIT_BREAKER_THRESHOLD, "bootstrap_seed": C11_BOOTSTRAP_SEED, "bootstrap_resamples": BOOTSTRAP_RESAMPLES,
        "confidence_level": CONFIDENCE_LEVEL, "idempotency_key_scheme": IDEMPOTENCY_KEY_SCHEME}


FROZEN_CONSTANTS: Mapping[str, Any] = {
    "top_k": 4, "prompt_token_budget": 3500, "max_completion_tokens": 1024, "provider_timeout_seconds": 30,
    "lease_seconds": 60, "max_request_reservation": 4524, "provider_call_cap": 48, "max_calls_per_question": 2,
    "run_token_budget": 217_152, "pacing_seconds": 5.0, "min_call_interval_seconds": 14.0,
    "circuit_breaker_threshold": 3, "bootstrap_seed": 42,
    "bootstrap_resamples": 10_000, "confidence_level": 0.95, "idempotency_key_scheme": "c11.{run_id}.{question_id}"}


def check_runtime_config(model: str, daily_token_limit: int, expectations: Expectations,
                         ) -> tuple[list[Finding], dict[str, Any]]:
    """Takes the two settings values it needs, never the settings object: no API key can reach a finding or a fact."""
    findings = [Finding(CONSTANT_DRIFT, name) for name, value in approved_constants().items()
                if FROZEN_CONSTANTS[name] != value or type(FROZEN_CONSTANTS[name]) is not type(value)]
    prompt_hash = hashlib.sha256(SYSTEM_PROMPT.encode("utf-8")).hexdigest()
    for name, ok in (("model", model == expectations.model),
                     ("daily_token_limit", daily_token_limit == expectations.daily_token_limit),
                     ("system_prompt_sha256", prompt_hash == expectations.system_prompt_sha256)):
        if not ok:
            findings.append(Finding(CONFIG_MISMATCH, name))
    facts = {"model": model, "daily_token_limit": daily_token_limit, "system_prompt_sha256": prompt_hash,
             **{k: v for k, v in approved_constants().items() if k not in ("run_token_budget", "provider_call_cap",
                                                                          "max_calls_per_question",
                                                                          "max_request_reservation",
                                                                          "min_call_interval_seconds")}}
    return findings, facts


# ---------------------------------------------------------------------------------------------------- scratch database
def database_name_from_url(url: str) -> str | None:
    """The database name of a URL, or ``None``. The URL (and any password in it) is never returned or logged."""
    if type(url) is not str:
        return None
    try:
        name = urlsplit(url).path.lstrip("/")
    except ValueError:
        return None
    return name if name and "/" not in name else None


_ALLOWED_SQL = frozenset({snapshot.SESSION_QUERY, snapshot.IDENTITY_QUERY, snapshot.SCHEMA_QUERY,
                          snapshot.COUNT_QUERY, *snapshot.TABLE_QUERIES.values()})


def guard_read_only(run_query: snapshot.RunQuery) -> snapshot.RunQuery:
    """Pass only the SELECT statements of ``snapshot`` through; anything else is refused before it reaches the database."""
    def guarded(sql: str) -> Sequence[Mapping[str, object]]:
        if sql not in _ALLOWED_SQL:
            raise PreflightError("SQL_NOT_ALLOWED")
        return run_query(sql)

    return guarded


def check_scratch_database(database_name: str | None, expectations: Expectations, *,
                           run_query: snapshot.RunQuery | None = None, embedder_signature: str | None = None,
                           clock: Callable[[], datetime] | None = None) -> tuple[list[Finding], dict[str, Any], list[str]]:
    """Name checks always; the snapshot comparison only when a read-only ``run_query`` is supplied (else deferred)."""
    deferred: list[str] = []
    if not database_name:
        return [Finding(DATABASE_NAME_INVALID)], {}, deferred
    findings: list[Finding] = []
    if database_name == SCRATCH_FORBIDDEN_DB:
        findings.append(Finding(DATABASE_IS_APPLICATION_DB))
    elif database_name != expectations.scratch_database_name:
        findings.append(Finding(DATABASE_NAME_MISMATCH))
    facts: dict[str, Any] = {"scratch_database_name": database_name}
    if run_query is None:
        deferred.append(DEFERRED_SNAPSHOT)
    elif not findings:  # never read a database whose name was refused
        try:
            taken = snapshot.collect_snapshot(guard_read_only(run_query),
                                              created_at=(clock or (lambda: datetime.now(timezone.utc)))())
            problems = snapshot.verify_snapshot(taken)
        except (EvaluationDataError, PreflightError):
            return [Finding(SNAPSHOT_UNREADABLE)], facts, deferred
        if problems:
            return [Finding(SNAPSHOT_UNREADABLE)], facts, deferred
        if taken["database"].get("database_name") != database_name:
            findings.append(Finding(DATABASE_NAME_MISMATCH, "session"))
        if not hmac.compare_digest(taken["fingerprint"], expectations.snapshot_fingerprint):
            findings.append(Finding(SNAPSHOT_FINGERPRINT_MISMATCH))
        counts = {table: taken["tables"][table]["row_count"] for table in snapshot.TABLES}
        if counts != dict(expectations.snapshot_row_counts):
            findings.append(Finding(SNAPSHOT_COUNTS_MISMATCH))
        signatures = tuple(sorted({row["indexed_signature"] for row in taken["tables"]["documents"]["rows"]
                                   if row.get("indexed_signature")}))
        if signatures != expectations.indexed_signatures:
            findings.append(Finding(SNAPSHOT_SIGNATURE_MISMATCH))
        facts.update(corpus_fingerprint=taken["fingerprint"], indexed_signatures=signatures)
        if signatures:
            facts["indexed_signature"] = canonical_indexed_signature(signatures)
    if embedder_signature is None:
        deferred.append(DEFERRED_EMBEDDER)
    elif embedder_signature != expectations.embedder_signature:
        findings.append(Finding(EMBEDDER_SIGNATURE_MISMATCH))
    else:
        facts["embedder_signature"] = embedder_signature
    return findings, facts, deferred


# -------------------------------------------------------------------------------------------------- evidence and backup
def check_evidence_directory(path: object, repo_root: Path) -> tuple[list[Finding], dict[str, Any]]:
    """Nothing is created: the directory must be absent or empty, outside the repository and any Git working tree."""
    given = clean_absolute(path)
    if given is None or not given.parent.is_dir():
        return [Finding(EVIDENCE_PATH_INVALID)], {}
    if resolved_inside(given, repo_root):
        return [Finding(EVIDENCE_INSIDE_GIT, "repository")], {}
    try:
        ensure_outside_git(given)
    except EvidenceError:
        return [Finding(EVIDENCE_INSIDE_GIT, "work_tree")], {}
    if given.exists() or given.is_symlink():
        if not given.is_dir():
            return [Finding(EVIDENCE_PATH_INVALID)], {}
        if any(given.iterdir()):
            return [Finding(EVIDENCE_NOT_EMPTY)], {}
    return [], {"evidence_directory_state": "empty" if given.exists() else "absent"}


def check_backup(path: object, repo_root: Path, expectations: Expectations) -> tuple[list[Finding], dict[str, Any]]:
    """Read-only: stream the file through SHA-256 and compare with the recorded size and checksum."""
    given = clean_absolute(path)
    if given is None or resolved_inside(given, repo_root):
        return [Finding(BACKUP_PATH_INVALID)], {}
    try:
        info = given.lstat()
        regular = given.is_file() and not given.is_symlink()
    except OSError:
        return [Finding(BACKUP_MISSING)], {}
    if not regular:
        return [Finding(BACKUP_PATH_INVALID)], {}
    if info.st_size != expectations.backup_size_bytes:
        return [Finding(BACKUP_SIZE_MISMATCH)], {}
    digest = hashlib.sha256()
    try:
        with open(given, "rb") as handle:
            for block in iter(lambda: handle.read(_CHUNK), b""):
                digest.update(block)
    except OSError:
        return [Finding(BACKUP_MISSING)], {}
    if not hmac.compare_digest(digest.hexdigest(), expectations.backup_sha256):
        return [Finding(BACKUP_CHECKSUM_MISMATCH)], {}
    return [], {"backup_id": expectations.backup_id, "backup_sha256": digest.hexdigest()}


# --------------------------------------------------------------------------------------------------- classifier review
def check_classifier_review(review_status: str, pattern_table_sha256: str, expectations: Expectations,
                            ) -> list[Finding]:
    """A live run needs the owner's recorded approval of exactly this table; ``draft_ai`` never passes."""
    findings: list[Finding] = []
    if review_status != REVIEWED_APPROVED:
        findings.append(Finding(CLASSIFIER_NOT_REVIEWED))
    if not hmac.compare_digest(pattern_table_sha256, expectations.approved_pattern_table_sha256):
        findings.append(Finding(CLASSIFIER_HASH_NOT_APPROVED))
    return findings


# ------------------------------------------------------------------------------------------------- import locations
def _locate(name: str) -> str | None:
    """Where ``name`` is (or would be) imported from: the loaded module's file, else the import system's answer."""
    loaded = sys.modules.get(name)
    if loaded is not None:
        return getattr(loaded, "__file__", None)
    spec = importlib.util.find_spec(name)
    return None if spec is None else spec.origin


def check_import_locations(root: Path, locate: Callable[[str], str | None] = _locate,
                           ) -> tuple[list[Finding], dict[str, Any]]:
    """Every runtime module must resolve to exactly its file under ``root``. Both paths are fully resolved (links,
    ``..``, case on Windows) before they are compared, so a stale install, a ``PYTHONPATH`` or ``sys.path`` shadow, a
    zipped or sourceless copy, or a same-named file elsewhere in the repository is refused. Findings name the module,
    never a path."""
    from app.rag.evaluation.rag_run_prep import origin_problem  # noqa: PLC0415 - heavy, lazy

    files, findings = runtime_files(root)
    for name, relative in files:
        if name in C11_RUNTIME_ARTIFACTS:
            continue  # data files are hashed and tracked, not imported
        try:
            origin = locate(name)
        except Exception:  # noqa: BLE001 - an import that fails here is an import that cannot be verified
            findings.append(Finding(IMPORT_UNRESOLVED, name))
            continue
        code = origin_problem(origin, root, root / relative)  # the one rule the execution gate applies too
        if code is not None:
            findings.append(Finding(code, name))
    return findings, {}


# ---------------------------------------------------------------------------------------------------------- environment
def collect_environment_facts(version_of: Callable[[str], str] = importlib.metadata.version,
                              python_version: Callable[[], str] = platform.python_version,
                              ) -> tuple[list[Finding], dict[str, Any]]:
    """The Python version and the installed versions of ``RELEVANT_DISTRIBUTIONS``. Recorded, not compared: no
    approved versions exist yet, and none are invented. A missing distribution is a finding."""
    findings: list[Finding] = []
    versions: dict[str, str] = {}
    for name in RELEVANT_DISTRIBUTIONS:
        try:
            versions[name] = version_of(name)
        except importlib.metadata.PackageNotFoundError:
            findings.append(Finding(DEPENDENCY_NOT_INSTALLED, name))
    canonical = json.dumps(versions, sort_keys=True, separators=(",", ":"), ensure_ascii=False)
    return findings, {"python_version": python_version(), "dependency_versions": versions,
                      "dependency_versions_sha256": hashlib.sha256(canonical.encode("utf-8")).hexdigest()}


def canonical_indexed_signature(signatures: Iterable[str]) -> str:
    """The run identity's single ``indexed_signature`` string for the distinct signatures of the indexed documents.

    Format: a JSON array of the distinct signatures in ascending code-point order, with no whitespace and no ASCII
    escaping, for example ``["sig-a","sig-b"]``; one signature gives ``["sig-a"]``. The same set always gives the same
    string, independent of order or duplicates, and the encoding is unambiguous whatever characters a signature holds.
    An empty set, an empty signature or a non-string is refused."""
    items = list(signatures)
    if not items or not all(type(x) is str and x for x in items):
        raise PreflightError("INDEXED_SIGNATURE_INVALID")  # validated before sorting: mixed types cannot reach sorted()
    distinct = sorted(set(items))
    return json.dumps(distinct, separators=(",", ":"), ensure_ascii=False)


# ------------------------------------------------------------------------------------------- identity responsibilities
_RUN_ID = re.compile(r"[A-Za-z0-9][A-Za-z0-9_-]{0,63}\Z")
_TIMESTAMP = re.compile(r"\d{4}-\d{2}-\d{2}T\d{2}:\d{2}:\d{2}Z\Z")


@dataclass(frozen=True, slots=True)
class RunnerMetadata:
    """Known when the run starts: chosen by the runner, never by the preflight."""

    run_id: str
    started_at: str

    def __post_init__(self) -> None:
        if (type(self.run_id) is not str or not _RUN_ID.match(self.run_id) or type(self.started_at) is not str
                or not _TIMESTAMP.match(self.started_at)):
            raise PreflightError("RUNNER_METADATA_INVALID")


@dataclass(frozen=True, slots=True)
class PostRunMetadata:
    """Known only when the run has finished: the end time and the corpus fingerprint taken again afterwards."""

    finished_at: str
    corpus_fingerprint_after: str

    def __post_init__(self) -> None:
        if (type(self.finished_at) is not str or not _TIMESTAMP.match(self.finished_at)
                or type(self.corpus_fingerprint_after) is not str or not _HEX64.match(self.corpus_fingerprint_after)):
            raise PreflightError("POST_RUN_METADATA_INVALID")


_RENAMED_FACTS = {"corpus_fingerprint": "corpus_fingerprint_before"}


def build_identity_fields(report: PreflightReport, runner: RunnerMetadata, post: PostRunMetadata) -> dict[str, Any]:
    """The complete ``RagRunIdentity`` arguments, from the three sources that own them (and no others).

    Refused unless the preflight allows a live run: an identity is never assembled from a failed or deferred
    preflight. Each field comes from exactly one source; the result must be exactly the set of identity fields."""
    if not isinstance(report, PreflightReport) or not report.live_run_allowed:
        raise PreflightError("PREFLIGHT_NOT_PASSED")
    wanted = {f.name for f in fields(RagRunIdentity)}
    owned = {"run_id", "started_at", "finished_at", "corpus_fingerprint_after"}
    assembled: dict[str, Any] = {name: value for name, value in report.facts.items() if name in wanted - owned}
    for fact, field_name in _RENAMED_FACTS.items():
        if fact in report.facts:
            assembled[field_name] = report.facts[fact]
    assembled.update(run_id=runner.run_id, started_at=runner.started_at, finished_at=post.finished_at,
                     corpus_fingerprint_after=post.corpus_fingerprint_after)
    if set(assembled) != wanted:
        raise PreflightError("IDENTITY_FIELDS_INCOMPLETE")
    return assembled


# ------------------------------------------------------------------------------------------------ expectations loader
def load_expectations(path: object, expected_sha256: str, repo_root: Path) -> Expectations:
    """Read the external expectations file. It must be an absolute path with no link in it, outside the repository and
    outside every Git working tree, a regular file of reasonable size. Its bytes are read once, hashed, and only a
    file whose SHA-256 equals the pinned value is parsed (``parse_expectations``; closed schema, unknown fields
    refused). Errors are stable codes; nothing read from the file is ever in one."""
    given = clean_absolute(path)
    if given is None:
        raise PreflightError(EXPECTATIONS_PATH_INVALID)
    if resolved_inside(given, repo_root):
        raise PreflightError(EXPECTATIONS_INSIDE_REPO)
    try:
        ensure_outside_git(given)
    except EvidenceError:
        raise PreflightError(EXPECTATIONS_INSIDE_GIT) from None
    try:
        info = given.lstat()
        if not given.is_file() or given.is_symlink() or info.st_size > EXPECTATIONS_MAX_BYTES:
            raise PreflightError(EXPECTATIONS_PATH_INVALID)
        data = given.read_bytes()
    except OSError:
        raise PreflightError(EXPECTATIONS_UNREADABLE) from None
    return parse_expectations(data, expected_sha256)


# ---------------------------------------------------------------------------------------------------------- the preflight
@dataclass(frozen=True, slots=True)
class PreflightInputs:
    repo_root: Path
    expectations: Expectations
    model: str
    daily_token_limit: int
    database_url: str
    evidence_directory: Path
    backup_path: Path
    git: GitRunner
    run_query: snapshot.RunQuery | None = None  # a read-only REPEATABLE READ session; None defers the snapshot
    embedder_signature: str | None = None  # None defers the embedder check


def _guarded(check: str, call: Callable[[], Any], default: Any, findings: list[Finding]) -> Any:
    """Run one check. An unexpected failure of any collaborator becomes ``CHECK_FAILED@<check>``: no exception text,
    class name or argument is kept, so a key, a URL, a question or a path cannot reach a finding."""
    try:
        return call()
    except Exception:  # noqa: BLE001 - deliberate: nothing a collaborator raises may escape or be echoed
        findings.append(Finding(CHECK_FAILED, check))
        return default


def run_preflight(inputs: PreflightInputs, *, collect_identity: Callable[..., Any] | None = None,
                  locate: Callable[[str], str | None] = _locate,
                  environment: Callable[[], tuple[list[Finding], dict[str, Any]]] = collect_environment_facts,
                  **dataset_loaders: Any) -> PreflightReport:
    """Run every check and collect every finding. Nothing short-circuits another check except what it depends on."""
    from app.rag.evaluation import rag_run_prep  # noqa: PLC0415 - heavy, lazy

    collect = collect_identity or rag_run_prep.collect_runtime_identity
    expectations, root = inputs.expectations, inputs.repo_root
    findings: list[Finding] = []
    facts: dict[str, Any] = {"withheld_files_check": WITHHELD_FILES_NOT_PERFORMED}
    deferred: list[str] = []

    def gather(check: str, call: Callable[[], tuple[list[Finding], dict[str, Any]]]) -> None:
        found, more = _guarded(check, call, ([], {}), findings)
        findings.extend(found)
        facts.update(more)

    identity = None
    try:
        identity = collect(root)
    except rag_run_prep.RunPrepError as exc:
        findings.append(Finding(exc.code))
    except Exception:  # noqa: BLE001 - see _guarded
        findings.append(Finding(CHECK_FAILED, "runtime_identity"))
    if identity is not None:
        facts.update(identity.identity_fields())
        findings += _guarded("classifier_review", lambda: check_classifier_review(
            identity.review_status, identity.pattern_table_sha256, expectations), [], findings)
        gather("git_identity", lambda: check_git_identity(root, inputs.git, expectations.git_commit,
                                                          identity.code_identity_sha256))
    gather("import_locations", lambda: check_import_locations(root, locate))
    gather("environment", environment)
    gather("dataset", lambda: check_dataset(root, expectations.freeze_record_sha256, **dataset_loaders))
    gather("runtime_config", lambda: check_runtime_config(inputs.model, inputs.daily_token_limit, expectations))

    def scratch() -> tuple[list[Finding], dict[str, Any]]:
        found, more, later = check_scratch_database(
            database_name_from_url(inputs.database_url), expectations, run_query=inputs.run_query,
            embedder_signature=inputs.embedder_signature)
        deferred.extend(later)
        return found, more

    gather("scratch_database", scratch)
    gather("evidence_directory", lambda: check_evidence_directory(inputs.evidence_directory, root))
    gather("backup", lambda: check_backup(inputs.backup_path, root, expectations))
    if not findings and "gate_files_sha256" not in facts:
        findings.append(Finding(GATE_FILES_UNVERIFIED))  # a pass always carries the digest the execution gate needs
    return PreflightReport(tuple(findings), tuple(deferred), facts, identity)


__all__ = [
    "EXPECTATIONS_FORMAT", "Expectations", "Finding", "FROZEN_CONSTANTS", "GitResult", "PostRunMetadata",
    "PreflightError", "PreflightInputs", "PreflightReport", "REVIEWED_APPROVED", "RunnerMetadata",
    "approved_constants", "build_identity_fields", "canonical_indexed_signature", "check_backup",
    "check_classifier_review", "check_dataset", "check_evidence_directory", "check_git_identity",
    "check_import_locations", "check_runtime_config", "check_scratch_database", "collect_environment_facts",
    "database_name_from_url", "format_report", "guard_read_only", "load_expectations", "make_git_runner",
    "parse_expectations", "run_preflight", "runtime_files"]
