"""C11 preflight (offline): Git/runtime identity, dataset gate, config, scratch database, evidence, backup, classifier gate.

Git checks run against a throwaway repository in a temporary directory (a copy of the runtime files, ``git init``);
the project repository is never touched. The database is a fake query function. Nothing reads a protected dataset
file or opens a database or provider. Run focused:
    pytest tests/test_evaluation_rag_preflight.py --noconftest
"""
import copy
import hashlib
import importlib
import json
import ntpath
import os
import shutil
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path, PureWindowsPath
from types import SimpleNamespace

import pytest
from pydantic import SecretStr

from app.core.chat_config import ChatSettings
from app.rag.evaluation import rag_abstention as a
from app.rag.evaluation import rag_capture as cap
from app.rag.evaluation import rag_preflight as pf
from app.rag.evaluation import rag_report as r
from app.rag.evaluation import rag_run_prep as prep
from app.rag.evaluation import snapshot as sn
from app.rag.evaluation.schema import EvaluationDataError, Issue
from tests.test_evaluation_snapshot import FakeDatabase, baseline_rows

ROOT = Path(__file__).resolve().parents[1]
H = "a" * 64
COMMIT = "b" * 40
CANARY_KEY = "gsk_CANARY_SECRET_KEY_VALUE"
CANARY_TEXT = "CANARY QUESTION TEXT"


def sha(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


# ---------------------------------------------------------------------------------------------------- expectations
def expectation_data(**over):
    body = {
        "format": pf.EXPECTATIONS_FORMAT, "git_commit": COMMIT, "freeze_record_sha256": H, "model": "m",
        "daily_token_limit": 10_000_000, "system_prompt_sha256": sha(pf.SYSTEM_PROMPT.encode()),
        "scratch_database": {"name": "scratch_x", "snapshot_fingerprint": H, "row_counts": {t: 1 for t in sn.TABLES},
                             "indexed_signatures": ["sig"], "embedder_signature": "emb"},
        "backup": {"id": "bk1", "sha256": H, "size_bytes": 3}, "classifier": {"approved_pattern_table_sha256": H}}
    body.update(over)
    return body


def make_expectations(**over):
    data = json.dumps(expectation_data(**over)).encode()
    return pf.parse_expectations(data, sha(data))


def test_expectations_parse_when_pinned_and_closed():
    e = make_expectations()
    assert e.git_commit == COMMIT and e.indexed_signatures == ("sig",) and e.backup_size_bytes == 3


@pytest.mark.parametrize("mutate", [
    lambda d: d.update(format="other"), lambda d: d.update(extra=1), lambda d: d.pop("model"),
    lambda d: d.update(git_commit="abc"), lambda d: d.update(daily_token_limit="10"), lambda d: d.update(daily_token_limit=True),
    lambda d: d["backup"].update(sha256="zz"), lambda d: d["scratch_database"]["row_counts"].pop("users"),
    lambda d: d["scratch_database"].update(indexed_signatures=[1]), lambda d: d["classifier"].update(x=1),
])
def test_expectations_reject_malformed_data(mutate):
    body = expectation_data()
    mutate(body)
    data = json.dumps(body).encode()
    with pytest.raises(pf.PreflightError):
        pf.parse_expectations(data, sha(data))


def test_expectations_must_match_their_pinned_hash_and_be_strict_json():
    data = json.dumps(expectation_data()).encode()
    for bad in (H, "x", None):
        with pytest.raises(pf.PreflightError):
            pf.parse_expectations(data, bad)
    for raw in (b'{"a":1,"a":2}', b"{", b'{"daily_token_limit":NaN}', b"\xff"):
        with pytest.raises(pf.PreflightError):
            pf.parse_expectations(raw, sha(raw))
    with pytest.raises(pf.PreflightError):
        pf.parse_expectations("text", H)  # type: ignore[arg-type]


# -------------------------------------------------------------------------------------------------------- git (real, temporary)
def run_git(repo, *args):
    done = subprocess.run(["git", "-C", str(repo), "-c", "user.email=t@t", "-c", "user.name=t", "-c", "core.autocrlf=false",
                           *args], capture_output=True, check=True)
    return done.stdout.decode().strip()


@pytest.fixture()
def repo(tmp_path):
    """A temporary repository holding a copy of every runtime file and gate file, committed."""
    root = tmp_path / "repo"
    names = [p for _, p in pf.runtime_files(ROOT)[0]] + list(pf.GATE_FILES)
    for relative in names:
        target = root / relative
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(ROOT / relative, target)
    (root / "unrelated.txt").write_text("x")
    run_git(root, "init", "-q")
    run_git(root, "add", "-A")
    run_git(root, "commit", "-q", "-m", "c")
    return root


def identity_of(root):
    return prep.collect_runtime_identity(root).code_identity_sha256


def codes(findings):
    return sorted((f.code, f.location) for f in findings)


def check(root, commit=None, identity=None, **kw):
    git = pf.make_git_runner(root)
    return pf.check_git_identity(root, git, commit or run_git(root, "rev-parse", "HEAD"), identity or identity_of(root), **kw)


def a_runtime_path():
    return "app/rag/evaluation/rag_run_controls.py"


def test_a_clean_committed_tree_passes_and_the_committed_identity_equals_the_working_one(repo):
    findings, facts = check(repo)
    assert findings == [] and facts["tracked_tree_clean"] and facts["index_clean"] and facts["untracked_runtime_files"] == ()
    assert facts["committed_code_identity_sha256"] == identity_of(repo)


def test_the_expected_commit_must_match_head_and_be_well_formed(repo):
    assert codes(check(repo, commit="c" * 40)[0]) == [(pf.GIT_COMMIT_MISMATCH, "")]
    assert codes(check(repo, commit="HEAD")[0]) == [(pf.EXPECTED_COMMIT_INVALID, "")]


def test_a_modified_runtime_file_is_rejected(repo):
    (repo / a_runtime_path()).write_text((repo / a_runtime_path()).read_text() + "\n# edit\n")
    findings, facts = check(repo, identity="0" * 64)
    assert (pf.RUNTIME_FILE_MODIFIED, a_runtime_path()) in codes(findings) and not facts["tracked_tree_clean"]


def test_crlf_line_endings_are_not_a_modification(repo):
    path = repo / a_runtime_path()
    path.write_bytes(path.read_bytes().replace(b"\n", b"\r\n"))
    findings, facts = check(repo)
    assert findings == [] and facts["tracked_tree_clean"]


def test_a_staged_change_to_a_runtime_file_is_rejected_even_when_the_working_file_is_restored(repo):
    path = repo / a_runtime_path()
    original = path.read_bytes()
    path.write_bytes(original + b"\n# edit\n")
    run_git(repo, "add", a_runtime_path())
    path.write_bytes(original)
    findings, facts = check(repo)
    assert (pf.RUNTIME_FILE_STAGED_CHANGE, a_runtime_path()) in codes(findings) and not facts["index_clean"]


def test_an_untracked_runtime_file_is_rejected(repo):
    run_git(repo, "rm", "-q", "--cached", a_runtime_path())
    run_git(repo, "commit", "-q", "-m", "drop")
    findings, facts = check(repo)
    assert (pf.RUNTIME_FILE_UNTRACKED, a_runtime_path()) in codes(findings)
    assert facts["untracked_runtime_files"] == (a_runtime_path(),)


def test_a_runtime_file_added_to_the_index_but_not_committed_is_rejected(repo):
    run_git(repo, "rm", "-q", "--cached", a_runtime_path())
    run_git(repo, "commit", "-q", "-m", "drop")
    run_git(repo, "add", a_runtime_path())
    findings, _ = check(repo)
    assert (pf.RUNTIME_FILE_NOT_COMMITTED, a_runtime_path()) in codes(findings)


def test_a_missing_runtime_file_is_rejected(repo):
    (repo / a_runtime_path()).unlink()
    findings, _ = check(repo, identity="0" * 64)
    assert (pf.RUNTIME_FILE_MISSING, "app.rag.evaluation.rag_run_controls") in codes(findings)


def test_the_committed_identity_must_equal_the_working_identity(repo):
    assert (pf.CODE_IDENTITY_MISMATCH, "") in codes(check(repo, identity="0" * 64)[0])


def test_the_pattern_table_artifact_is_checked_like_a_module(repo):
    artifact = r.C11_RUNTIME_ARTIFACTS[0]
    (repo / artifact).write_bytes((repo / artifact).read_bytes() + b" ")
    assert (pf.RUNTIME_FILE_MODIFIED, artifact) in codes(check(repo, identity="0" * 64)[0])


def test_the_gate_files_must_be_committed_and_unmodified_too(repo):
    gate = pf.GATE_FILES[0]
    (repo / gate).write_text((repo / gate).read_text() + "\n# loosened\n")
    assert (pf.RUNTIME_FILE_MODIFIED, gate) in codes(check(repo)[0])


def test_unrelated_dirty_untracked_or_staged_files_are_not_required_clean(repo):
    (repo / "unrelated.txt").write_text("changed")
    (repo / "new_untracked.txt").write_text("n")
    (repo / "staged.txt").write_text("s")
    run_git(repo, "add", "staged.txt")
    findings, facts = check(repo)
    assert findings == [] and facts["tracked_tree_clean"] and facts["index_clean"]


def test_the_checks_do_not_change_the_repository(repo):
    path = repo / a_runtime_path()
    path.write_bytes(path.read_bytes() + b"\n# edit\n")
    (repo / "u.txt").write_text("u")
    before = (sha((repo / ".git" / "index").read_bytes()), run_git(repo, "status", "--porcelain=v1", "-uall"),
              run_git(repo, "rev-parse", "HEAD"), sorted(p.name for p in (repo / ".git").iterdir()))
    check(repo)
    after = (sha((repo / ".git" / "index").read_bytes()), run_git(repo, "status", "--porcelain=v1", "-uall"),
             run_git(repo, "rev-parse", "HEAD"), sorted(p.name for p in (repo / ".git").iterdir()))
    assert before == after


def test_a_directory_that_is_not_the_repository_root_is_refused(repo, tmp_path):
    inner = repo / "sub"
    inner.mkdir()
    findings, _ = pf.check_git_identity(inner, pf.make_git_runner(inner), COMMIT, H)
    assert codes(findings) == [(pf.GIT_TOPLEVEL_MISMATCH, "")]


def test_git_is_run_without_git_environment_variables_and_without_a_shell(monkeypatch, tmp_path):
    seen = {}

    def fake_run(command, **kwargs):
        seen.update(command=command, **kwargs)
        return SimpleNamespace(returncode=0, stdout=b"")

    monkeypatch.setenv("GIT_DIR", "/elsewhere")
    monkeypatch.setattr(pf.subprocess, "run", fake_run)
    pf.make_git_runner(tmp_path)(["status"])
    assert seen["shell"] is False and not any(k.upper().startswith("GIT_") for k in seen["env"])
    assert "--no-optional-locks" in seen["command"] and "core.fsmonitor=false" in seen["command"]


def test_git_unavailable_is_a_finding_not_a_crash(tmp_path):
    def broken(_arguments):
        raise OSError("no git")
    assert codes(pf.check_git_identity(tmp_path, broken, COMMIT, H)[0]) == [(pf.GIT_UNAVAILABLE, "")]


# -------------------------------------------------------------------------------------------------------------- dataset
class Q(SimpleNamespace):
    pass


def dataset_doubles(*, answerable=26, unanswerable=10, record=H, version=pf.EXPECTED_DATASET_VERSION, dev=H, manifest=H,
                    inputs_dev=H, inputs_manifest=H):
    binding = SimpleNamespace(record_sha256=record, dataset_version=version, dev_file_sha256="1" * 64,
                              dataset_json_sha256="2" * 64, manifest_file_sha256="3" * 64,
                              canonical_manifest_sha256=manifest, dev_label_binding_sha256=dev)
    qs = [Q(question_id=f"q{i:02d}", answerable=i < answerable) for i in range(answerable + unanswerable)]
    inputs = SimpleNamespace(questions=tuple(qs), answerable=tuple(q for q in qs if q.answerable),
                             unanswerable=tuple(q for q in qs if not q.answerable), dev_dataset_sha256=inputs_dev,
                             manifest_sha256=inputs_manifest)
    return binding, inputs


@pytest.fixture()
def mapping_ok(monkeypatch):
    monkeypatch.setattr(prep, "to_eval_questions", lambda questions: tuple(questions))


def run_dataset(binding, inputs, expected=H, seen=None):
    def load_binding(root):
        if seen is not None:
            seen.append(("binding", root))
        return binding

    def load_inputs(dev_path, corpus_dir):
        if seen is not None:
            seen.append(("inputs", dev_path, corpus_dir))
        return inputs

    return pf.check_dataset(Path("/repo"), expected, load_binding=load_binding, load_inputs=load_inputs)


def test_a_consistent_dataset_passes_and_reports_only_identity_facts(mapping_ok):
    seen = []
    findings, facts = run_dataset(*dataset_doubles(), seen=seen)
    assert findings == [] and facts["split"] == "dev" and facts["test_split_read"] is False
    assert len(facts["question_ids"]) == 36 and facts["answerable_count"] == 26 and facts["unanswerable_count"] == 10
    assert set(facts["dataset_files_read"]) == {"dev.jsonl", "dataset.json", "freeze_record.json", "manifest.json"}
    assert seen[1][1:] == (Path("/repo") / "eval/dataset/dev.jsonl", Path("/repo") / "eval/corpus")


def test_the_default_loaders_are_the_existing_mechanisms():
    from app.rag.evaluation.freeze_binding import load_freeze_binding
    from app.rag.evaluation.runner_inputs import load_dev_inputs
    defaults = pf.check_dataset.__kwdefaults__
    assert defaults["load_binding"] is load_freeze_binding and defaults["load_inputs"] is load_dev_inputs


@pytest.mark.parametrize("kwargs,expected_code", [
    ({"record": "9" * 64}, pf.DATASET_FREEZE_RECORD_MISMATCH), ({"version": "eval-dataset-v9.9.9"}, pf.DATASET_VERSION_MISMATCH),
    ({"inputs_dev": "9" * 64}, pf.DATASET_HASH_DISAGREEMENT), ({"inputs_manifest": "9" * 64}, pf.DATASET_HASH_DISAGREEMENT),
    ({"answerable": 25}, pf.DATASET_COUNTS_INVALID), ({"unanswerable": 11}, pf.DATASET_COUNTS_INVALID),
])
def test_dataset_inconsistencies_are_findings(mapping_ok, kwargs, expected_code):
    findings, _ = run_dataset(*dataset_doubles(**kwargs))
    assert expected_code in [f.code for f in findings]


def test_duplicate_question_ids_are_a_finding(mapping_ok):
    binding, inputs = dataset_doubles()
    inputs.questions[1].question_id = inputs.questions[0].question_id
    assert pf.DATASET_COUNTS_INVALID in [f.code for f in run_dataset(binding, inputs)[0]]


def test_a_failing_loader_yields_codes_and_locations_only():
    def load_binding(_root):
        raise EvaluationDataError([Issue("FREEZE_FILE_HASH_MISMATCH", "freeze_record.files.eval/dataset/dev.jsonl",
                                         CANARY_TEXT, "error")])
    findings, facts = pf.check_dataset(Path("/repo"), H, load_binding=load_binding, load_inputs=lambda *a: None)
    assert facts == {} and CANARY_TEXT not in repr(findings)
    assert findings == [pf.Finding(pf.DATASET_GATE_FAILED, "FREEZE_FILE_HASH_MISMATCH@freeze_record.files.eval/dataset/dev.jsonl")]


def test_the_mapping_failure_reports_a_code_and_never_a_question_text(monkeypatch):
    def refuse(_questions):
        raise prep.RunPrepError("QUESTION_INVALID", "q07")
    monkeypatch.setattr(prep, "to_eval_questions", refuse)
    findings, _ = run_dataset(*dataset_doubles())
    assert pf.Finding(pf.DATASET_MAPPING_FAILED, "QUESTION_INVALID") in findings


# -------------------------------------------------------------------------------------------------------------- config
def test_the_approved_constants_are_exactly_the_frozen_ones():
    assert pf.approved_constants() == dict(pf.FROZEN_CONSTANTS)
    frozen = pf.FROZEN_CONSTANTS
    assert (frozen["run_token_budget"], frozen["provider_call_cap"], frozen["max_request_reservation"]) == (217_152, 48, 4524)
    assert (frozen["pacing_seconds"], frozen["circuit_breaker_threshold"], frozen["max_calls_per_question"]) == (5.0, 3, 2)
    assert frozen["min_call_interval_seconds"] == 14.0 and type(frozen["min_call_interval_seconds"]) is float
    assert (frozen["bootstrap_seed"], frozen["bootstrap_resamples"], frozen["confidence_level"]) == (42, 10_000, 0.95)


def test_matching_settings_pass_and_the_facts_carry_the_identity_fields():
    findings, facts = pf.check_runtime_config("m", 10_000_000, make_expectations())
    assert findings == []
    assert facts["model"] == "m" and facts["daily_token_limit"] == 10_000_000 and facts["bootstrap_seed"] == 42
    assert facts["system_prompt_sha256"] == sha(pf.SYSTEM_PROMPT.encode())
    assert {"top_k", "prompt_token_budget", "max_completion_tokens", "provider_timeout_seconds", "lease_seconds",
            "pacing_seconds", "circuit_breaker_threshold", "idempotency_key_scheme"} <= set(facts)
    # like the cap and the budget, the call interval is bound by the frozen table but is not a field of the closed identity
    assert "min_call_interval_seconds" not in facts


@pytest.mark.parametrize("model,limit,over,expected", [
    ("other", 10_000_000, {}, "model"), ("m", 5, {}, "daily_token_limit"),
    ("m", 10_000_000, {"system_prompt_sha256": "9" * 64}, "system_prompt_sha256")])
def test_a_config_mismatch_is_a_finding(model, limit, over, expected):
    findings, _ = pf.check_runtime_config(model, limit, make_expectations(**over))
    assert pf.Finding(pf.CONFIG_MISMATCH, expected) in findings


@pytest.mark.parametrize("name,value", [("PACING_SECONDS", 1.0), ("MIN_CALL_INTERVAL_SECONDS", 13.0), ("CIRCUIT_BREAKER_THRESHOLD", 4),
                                        ("C11_RUN_TOKEN_BUDGET", 25_000),
                                        ("C11_BOOTSTRAP_SEED", 7), ("TOP_K", 5), ("PROVIDER_CALL_CAP", 49),
                                        ("BOOTSTRAP_RESAMPLES", 999)])
def test_a_drifted_constant_is_a_finding(monkeypatch, name, value):
    monkeypatch.setattr(pf, name, value)
    findings, _ = pf.check_runtime_config("m", 10_000_000, make_expectations())
    assert any(f.code == pf.CONSTANT_DRIFT for f in findings)


def test_the_config_check_never_sees_the_api_key():
    settings = ChatSettings(groq_api_key=SecretStr(CANARY_KEY), daily_token_limit=10_000_000, model="m")
    findings, facts = pf.check_runtime_config(settings.model, settings.daily_token_limit, make_expectations())
    report = pf.PreflightReport(tuple(findings), (), facts)
    assert CANARY_KEY not in repr(report) + pf.format_report(report) + json.dumps(facts, default=str)
    assert not any("key" in field or "secret" in field for field in pf.PreflightInputs.__dataclass_fields__)


# --------------------------------------------------------------------------------------------------------- scratch database
def test_the_database_name_is_taken_from_the_url_without_returning_the_url():
    assert pf.database_name_from_url("postgresql://u:pw@localhost:5432/documind_v4_scratch") == "documind_v4_scratch"
    for bad in ("", "postgresql://u:pw@h", "postgresql://u:pw@h/", "postgresql://h/a/b", None):
        assert pf.database_name_from_url(bad) is None


def test_the_application_database_is_refused_and_never_queried():
    called = []
    findings, _, deferred = pf.check_scratch_database(r.SCRATCH_FORBIDDEN_DB, make_expectations(),
                                                      run_query=lambda sql: called.append(sql))
    assert pf.Finding(pf.DATABASE_IS_APPLICATION_DB) in findings and called == []


def test_a_database_with_another_name_is_refused_and_never_queried():
    called = []
    findings, _, _ = pf.check_scratch_database("something_else", make_expectations(), run_query=lambda sql: called.append(sql))
    assert findings == [pf.Finding(pf.DATABASE_NAME_MISMATCH)] and called == []
    assert pf.check_scratch_database(None, make_expectations())[0] == [pf.Finding(pf.DATABASE_NAME_INVALID)]


def test_without_a_query_function_the_snapshot_and_embedder_checks_are_deferred_not_passed():
    findings, facts, deferred = pf.check_scratch_database("scratch_x", make_expectations())
    assert findings == [] and deferred == [pf.DEFERRED_SNAPSHOT, pf.DEFERRED_EMBEDDER]
    assert "corpus_fingerprint" not in facts and "embedder_signature" not in facts


def snapshot_expectations(fake):
    taken = sn.collect_snapshot(fake, created_at=datetime(2026, 1, 1, tzinfo=timezone.utc))
    signatures = sorted({row["indexed_signature"] for row in taken["tables"]["documents"]["rows"] if row["indexed_signature"]})
    return make_expectations(scratch_database={
        "name": "scratch_x", "snapshot_fingerprint": taken["fingerprint"],
        "row_counts": {t: taken["tables"][t]["row_count"] for t in sn.TABLES}, "indexed_signatures": signatures or ["sig"],
        "embedder_signature": "emb"}), signatures


def test_a_matching_snapshot_passes_through_only_the_allowed_read_only_statements():
    fake = FakeDatabase(identity_extra={"database_name": "scratch_x"})
    expectations, _ = snapshot_expectations(fake)
    fake.statements.clear()
    findings, facts, deferred = pf.check_scratch_database("scratch_x", expectations, run_query=fake, embedder_signature="emb")
    assert findings == [] and deferred == [] and facts["corpus_fingerprint"] == expectations.snapshot_fingerprint
    assert fake.statements and set(fake.statements) <= {sn.SESSION_QUERY, sn.IDENTITY_QUERY, sn.SCHEMA_QUERY, sn.COUNT_QUERY,
                                                       *sn.TABLE_QUERIES.values()}
    assert all(s.lstrip().upper().startswith("SELECT") for s in fake.statements)


def test_the_guard_refuses_any_other_statement_before_it_reaches_the_database():
    seen = []
    guarded = pf.guard_read_only(lambda sql: seen.append(sql) or [])
    for sql in ("DELETE FROM users", "SELECT 1", sn.SESSION_QUERY + " ; DROP TABLE users"):
        with pytest.raises(pf.PreflightError):
            guarded(sql)
    assert seen == []
    guarded(sn.SESSION_QUERY)
    assert seen == [sn.SESSION_QUERY]


def test_a_changed_corpus_a_wrong_count_a_wrong_signature_and_a_wrong_name_in_the_session_are_findings():
    fake = FakeDatabase(identity_extra={"database_name": "scratch_x"})
    expectations, _ = snapshot_expectations(fake)
    changed = copy.deepcopy(baseline_rows())
    changed["documents"][0]["filename"] = "tampered"
    findings, _, _ = pf.check_scratch_database("scratch_x", expectations,
                                               run_query=FakeDatabase(changed, identity_extra={"database_name": "scratch_x"}))
    assert pf.Finding(pf.SNAPSHOT_FINGERPRINT_MISMATCH) in findings
    wrong = make_expectations(scratch_database={**expectation_data()["scratch_database"],
                                                "snapshot_fingerprint": expectations.snapshot_fingerprint,
                                                "indexed_signatures": ["not-the-recorded-signature"]})
    findings, _, _ = pf.check_scratch_database("scratch_x", wrong, run_query=fake)
    assert {pf.SNAPSHOT_COUNTS_MISMATCH, pf.SNAPSHOT_SIGNATURE_MISMATCH} <= {f.code for f in findings}
    findings, _, _ = pf.check_scratch_database("scratch_x", expectations, run_query=FakeDatabase(
        identity_extra={"database_name": "documind_db"}))
    assert pf.Finding(pf.DATABASE_NAME_MISMATCH, "session") in findings


def test_a_session_that_is_not_read_only_is_an_unreadable_snapshot_finding_with_no_data_read():
    fake = FakeDatabase(read_only="off", identity_extra={"database_name": "scratch_x"})
    findings, _, _ = pf.check_scratch_database("scratch_x", make_expectations(), run_query=fake)
    assert findings == [pf.Finding(pf.SNAPSHOT_UNREADABLE)]
    assert not any(s in fake.statements for s in sn.TABLE_QUERIES.values())


def test_a_wrong_embedder_signature_is_a_finding():
    findings, _, _ = pf.check_scratch_database("scratch_x", make_expectations(), embedder_signature="other")
    assert pf.Finding(pf.EMBEDDER_SIGNATURE_MISMATCH) in findings


# ----------------------------------------------------------------------------------------------------------- evidence
def test_an_absent_evidence_directory_outside_the_repository_passes_and_is_not_created(tmp_path):
    repo = tmp_path / "repo"
    repo.mkdir()
    target = tmp_path / "evidence" / "run1"
    (tmp_path / "evidence").mkdir()
    findings, facts = pf.check_evidence_directory(target, repo)
    assert findings == [] and facts["evidence_directory_state"] == "absent" and not target.exists()


def test_an_existing_empty_evidence_directory_passes(tmp_path):
    (tmp_path / "repo").mkdir()
    (tmp_path / "e").mkdir()
    assert pf.check_evidence_directory(tmp_path / "e", tmp_path / "repo")[1]["evidence_directory_state"] == "empty"


def test_a_directory_holding_anything_is_never_reused(tmp_path):
    (tmp_path / "repo").mkdir()
    (tmp_path / "e").mkdir()
    (tmp_path / "e" / "journal.jsonl").write_text("old run")
    assert pf.check_evidence_directory(tmp_path / "e", tmp_path / "repo")[0] == [pf.Finding(pf.EVIDENCE_NOT_EMPTY)]
    assert (tmp_path / "e" / "journal.jsonl").read_text() == "old run"


def test_evidence_inside_the_repository_or_any_git_work_tree_is_refused(tmp_path):
    repo = tmp_path / "repo"
    (repo / "out").mkdir(parents=True)
    assert pf.check_evidence_directory(repo / "out", repo)[0][0].code == pf.EVIDENCE_INSIDE_GIT
    other = tmp_path / "other"
    (other / ".git").mkdir(parents=True)
    (other / "evidence").mkdir()
    assert pf.check_evidence_directory(other / "evidence", repo)[0][0] == pf.Finding(pf.EVIDENCE_INSIDE_GIT, "work_tree")


def test_relative_missing_parent_and_file_targets_are_invalid(tmp_path):
    (tmp_path / "repo").mkdir()
    (tmp_path / "f").write_text("x")
    for bad in ("relative/dir", tmp_path / "nope" / "run", tmp_path / "f", None, 5):
        assert pf.check_evidence_directory(bad, tmp_path / "repo")[0] == [pf.Finding(pf.EVIDENCE_PATH_INVALID)]


@pytest.mark.skipif(os.name == "nt", reason="symbolic links need privileges on Windows")
def test_a_link_in_the_evidence_path_is_refused(tmp_path):
    (tmp_path / "repo").mkdir()
    (tmp_path / "real").mkdir()
    (tmp_path / "link").symlink_to(tmp_path / "real")
    assert pf.check_evidence_directory(tmp_path / "link" / "run", tmp_path / "repo")[0] == [pf.Finding(pf.EVIDENCE_PATH_INVALID)]
    assert pf.check_evidence_directory(tmp_path / "link", tmp_path / "repo")[0] == [pf.Finding(pf.EVIDENCE_PATH_INVALID)]


# ------------------------------------------------------------------------------------------------------------- backup
def backup_expectations(data: bytes):
    return make_expectations(backup={"id": "bk1", "sha256": sha(data), "size_bytes": len(data)})


def test_a_backup_with_the_recorded_size_and_checksum_passes_and_is_not_modified(tmp_path):
    (tmp_path / "repo").mkdir()
    dump = tmp_path / "x.dump"
    dump.write_bytes(b"dump-bytes" * 300_000)  # larger than one read chunk
    before = dump.stat()
    findings, facts = pf.check_backup(dump, tmp_path / "repo", backup_expectations(dump.read_bytes()))
    assert findings == [] and facts == {"backup_id": "bk1", "backup_sha256": sha(dump.read_bytes())}
    after = dump.stat()
    assert (before.st_size, before.st_mtime_ns) == (after.st_size, after.st_mtime_ns)


def test_a_backup_with_a_different_checksum_or_size_is_refused(tmp_path):
    (tmp_path / "repo").mkdir()
    dump = tmp_path / "x.dump"
    dump.write_bytes(b"abc")
    same_size = make_expectations(backup={"id": "bk1", "sha256": H, "size_bytes": 3})
    assert pf.check_backup(dump, tmp_path / "repo", same_size)[0] == [pf.Finding(pf.BACKUP_CHECKSUM_MISMATCH)]
    other_size = make_expectations(backup={"id": "bk1", "sha256": sha(b"abc"), "size_bytes": 4})
    assert pf.check_backup(dump, tmp_path / "repo", other_size)[0] == [pf.Finding(pf.BACKUP_SIZE_MISMATCH)]


def test_a_missing_inside_repository_or_relative_backup_is_refused(tmp_path):
    repo = tmp_path / "repo"
    repo.mkdir()
    (repo / "in.dump").write_bytes(b"abc")
    expectations = backup_expectations(b"abc")
    assert pf.check_backup(tmp_path / "gone.dump", repo, expectations)[0] == [pf.Finding(pf.BACKUP_MISSING)]
    assert pf.check_backup(repo / "in.dump", repo, expectations)[0] == [pf.Finding(pf.BACKUP_PATH_INVALID)]
    assert pf.check_backup("x.dump", repo, expectations)[0] == [pf.Finding(pf.BACKUP_PATH_INVALID)]
    assert pf.check_backup(tmp_path, repo, expectations)[0] == [pf.Finding(pf.BACKUP_PATH_INVALID)]


# -------------------------------------------------------------------------------------------------- classifier review gate
def classifier_collector(repo, status):
    """A ``collect_identity`` double: the real runtime identity of ``repo`` with only ``review_status`` replaced. The shipped
    table is never edited here; a draft or an approved status is simulated."""
    real = prep.collect_runtime_identity(repo)

    class WithStatus:
        identity_fields = staticmethod(real.identity_fields)
        code_identity_sha256 = real.code_identity_sha256
        pattern_table_sha256 = real.pattern_table_sha256
        review_status = status

    return lambda root: WithStatus


def test_the_shipped_table_is_approved_and_the_gate_accepts_exactly_its_hash():
    assert a.review_status() == pf.REVIEWED_APPROVED
    pinned = make_expectations(classifier={"approved_pattern_table_sha256": a.pattern_table_sha256()})
    assert pf.check_classifier_review(a.review_status(), a.pattern_table_sha256(), pinned) == []
    other = make_expectations(classifier={"approved_pattern_table_sha256": "9" * 64})
    assert pf.check_classifier_review(a.review_status(), a.pattern_table_sha256(), other) == [
        pf.Finding(pf.CLASSIFIER_HASH_NOT_APPROVED)]


def test_a_draft_status_is_refused_even_when_its_hash_is_pinned():
    pinned = make_expectations(classifier={"approved_pattern_table_sha256": a.pattern_table_sha256()})
    assert pf.check_classifier_review("draft_ai", a.pattern_table_sha256(), pinned) == [
        pf.Finding(pf.CLASSIFIER_NOT_REVIEWED)]


def test_only_an_explicit_approval_of_exactly_this_table_passes():
    good = make_expectations(classifier={"approved_pattern_table_sha256": H})
    assert pf.check_classifier_review(pf.REVIEWED_APPROVED, H, good) == []
    assert pf.check_classifier_review(pf.REVIEWED_APPROVED, "9" * 64, good) == [pf.Finding(pf.CLASSIFIER_HASH_NOT_APPROVED)]
    for status in ("draft_ai", "reviewed", "approved", "", "REVIEWED_APPROVED"):
        assert pf.Finding(pf.CLASSIFIER_NOT_REVIEWED) in pf.check_classifier_review(status, H, good)


# ----------------------------------------------------------------------------------------------------- the whole preflight
def full_inputs(tmp_path, repo, **over):
    dump = tmp_path / "x.dump"
    dump.write_bytes(b"abc")
    (tmp_path / "ev").mkdir(exist_ok=True)
    expectations = make_expectations(backup={"id": "bk1", "sha256": sha(b"abc"), "size_bytes": 3},
                                     git_commit=run_git(repo, "rev-parse", "HEAD"))
    values = dict(repo_root=repo, expectations=expectations, model="m", daily_token_limit=10_000_000,
                  database_url="postgresql://u:pw@h/scratch_x", evidence_directory=tmp_path / "ev" / "run",
                  backup_path=dump, git=pf.make_git_runner(repo))
    values.update(over)
    return pf.PreflightInputs(**values)


def located(root):
    """A ``locate`` double that reports every runtime module at its expected file under ``root``."""
    table = dict(pf.runtime_files(root)[0])
    return lambda name: str(root / table[name])


ENVIRONMENT = ([], {"python_version": "3.12.4", "dependency_versions": {"x": "1"}, "dependency_versions_sha256": H})


def loaders(monkeypatch, repo):
    monkeypatch.setattr(prep, "to_eval_questions", lambda questions: tuple(questions))
    binding, inputs = dataset_doubles()
    return {"load_binding": lambda root: binding, "load_inputs": lambda *a: inputs, "locate": located(repo),
            "environment": lambda: ENVIRONMENT}


def test_the_full_preflight_with_the_shipped_approved_table_fails_until_its_hash_is_pinned_and_allows_no_live_run(
        tmp_path, repo, monkeypatch):
    report = pf.run_preflight(full_inputs(tmp_path, repo), **loaders(monkeypatch, repo))
    assert [f.code for f in report.findings] == [pf.CLASSIFIER_HASH_NOT_APPROVED]  # approved, but the default expectations do not pin it
    assert report.deferred == (pf.DEFERRED_SNAPSHOT, pf.DEFERRED_EMBEDDER)
    assert not report.passed and not report.live_run_allowed
    assert report.facts["code_identity_sha256"] == identity_of(repo) and report.facts["git_commit"]
    assert "FAILED" in pf.format_report(report) and "deferred scratch_database_snapshot" in pf.format_report(report)


def test_the_full_preflight_reports_a_draft_classifier_and_the_deferred_checks_and_allows_no_live_run(
        tmp_path, repo, monkeypatch):
    report = pf.run_preflight(full_inputs(tmp_path, repo), collect_identity=classifier_collector(repo, "draft_ai"),
                              **loaders(monkeypatch, repo))
    assert [f.code for f in report.findings] == [pf.CLASSIFIER_NOT_REVIEWED, pf.CLASSIFIER_HASH_NOT_APPROVED]
    assert report.deferred == (pf.DEFERRED_SNAPSHOT, pf.DEFERRED_EMBEDDER)
    assert not report.passed and not report.live_run_allowed
    assert report.facts["code_identity_sha256"] == identity_of(repo) and report.facts["git_commit"]
    assert "FAILED" in pf.format_report(report) and "deferred scratch_database_snapshot" in pf.format_report(report)


def test_a_fully_satisfied_preflight_with_nothing_deferred_allows_a_live_run(tmp_path, repo, monkeypatch):
    # An approved classifier is simulated through a collector double: the real table is never edited or approved here.
    real = prep.collect_runtime_identity(repo)

    class Approved:
        identity_fields = staticmethod(real.identity_fields)
        code_identity_sha256 = real.code_identity_sha256
        pattern_table_sha256 = real.pattern_table_sha256
        review_status = pf.REVIEWED_APPROVED
    fake = FakeDatabase(identity_extra={"database_name": "scratch_x"})
    inputs = full_inputs(tmp_path, repo, run_query=fake, embedder_signature="emb")
    snap, _ = snapshot_expectations(fake)
    expectations = make_expectations(
        git_commit=inputs.expectations.git_commit, backup={"id": "bk1", "sha256": sha(b"abc"), "size_bytes": 3},
        scratch_database={"name": "scratch_x", "snapshot_fingerprint": snap.snapshot_fingerprint,
                          "row_counts": dict(snap.snapshot_row_counts), "indexed_signatures": list(snap.indexed_signatures),
                          "embedder_signature": "emb"},
        classifier={"approved_pattern_table_sha256": real.pattern_table_sha256})
    inputs = full_inputs(tmp_path, repo, run_query=fake, embedder_signature="emb", expectations=expectations)
    report = pf.run_preflight(inputs, collect_identity=lambda root: Approved, **loaders(monkeypatch, repo))
    assert report.findings == () and report.deferred == () and report.live_run_allowed
    assert pf.format_report(report).startswith("preflight: PASSED; live run allowed")


def test_no_finding_fact_or_report_text_holds_a_secret_a_question_or_a_url(tmp_path, repo, monkeypatch):
    inputs = full_inputs(tmp_path, repo, database_url=f"postgresql://user:{CANARY_KEY}@h/scratch_x")
    report = pf.run_preflight(inputs, **loaders(monkeypatch, repo))
    text = repr(report) + pf.format_report(report)
    assert CANARY_KEY not in text and "postgresql" not in text and CANARY_TEXT not in text


def test_every_check_runs_even_when_an_earlier_one_fails(tmp_path, repo, monkeypatch):
    draft = classifier_collector(repo, "draft_ai")  # built before the tampering; the shipped table is approved
    (repo / a_runtime_path()).write_text("tampered")
    inputs = full_inputs(tmp_path, repo, database_url="postgresql://u:pw@h/documind_db", model="wrong",
                         evidence_directory=repo / "inside")
    report = pf.run_preflight(inputs, collect_identity=draft, **loaders(monkeypatch, repo))
    found = {f.code for f in report.findings}
    assert {pf.RUNTIME_FILE_MODIFIED, pf.DATABASE_IS_APPLICATION_DB, pf.CONFIG_MISMATCH, pf.EVIDENCE_INSIDE_GIT,
            pf.CLASSIFIER_NOT_REVIEWED} <= found


def test_preflight_module_stays_free_of_database_write_and_git_write_verbs():
    source = (ROOT / "app/rag/evaluation/rag_preflight.py").read_text(encoding="utf-8")
    for verb in ('"add"', '"commit"', '"push"', '"reset"', '"checkout"', '"clean"', '"stash"', "INSERT ", "UPDATE ", "DELETE ",
                 "DROP ", "pg_restore", "createdb", "dropdb", ".mkdir(", ".write_bytes(", ".write_text(", "unlink("):
        assert verb not in source, verb
    for protected in ("test.jsonl", "audit.jsonl", "WITHHELD_PATHS", "check_withheld_files"):
        assert protected not in source, protected  # the preflight neither names nor queries the withheld files
    assert "open(" not in source.replace('open(given, "rb")', "")


# =============================================================================================== review-driven additions
def passing_report(tmp_path, repo, monkeypatch):
    """A preflight with no finding and nothing deferred. The approved classifier is a collector double: the real table
    is never edited or approved here."""
    real = prep.collect_runtime_identity(repo)

    class Approved:
        identity_fields = staticmethod(real.identity_fields)
        code_identity_sha256 = real.code_identity_sha256
        pattern_table_sha256 = real.pattern_table_sha256
        review_status = pf.REVIEWED_APPROVED

    fake = FakeDatabase(identity_extra={"database_name": "scratch_x"})
    snap, _ = snapshot_expectations(fake)
    base = full_inputs(tmp_path, repo)
    expectations = make_expectations(
        git_commit=base.expectations.git_commit, backup={"id": "bk1", "sha256": sha(b"abc"), "size_bytes": 3},
        scratch_database={"name": "scratch_x", "snapshot_fingerprint": snap.snapshot_fingerprint,
                          "row_counts": dict(snap.snapshot_row_counts), "indexed_signatures": list(snap.indexed_signatures),
                          "embedder_signature": "emb"},
        classifier={"approved_pattern_table_sha256": real.pattern_table_sha256})
    inputs = full_inputs(tmp_path, repo, run_query=fake, embedder_signature="emb", expectations=expectations)
    return pf.run_preflight(inputs, collect_identity=lambda root: Approved, **loaders(monkeypatch, repo))


# ---- 1. the withheld files are not checked, and never reported as checked ---------------------------------------------
def test_the_withheld_file_check_is_gone_and_the_report_says_it_was_not_performed(tmp_path, repo, monkeypatch):
    for name in ("check_withheld_files", "WITHHELD_PATHS", "WITHHELD_FILE_TRACKED"):
        assert not hasattr(pf, name)
    report = pf.run_preflight(full_inputs(tmp_path, repo), **loaders(monkeypatch, repo))
    assert report.facts["withheld_files_check"] == r.WITHHELD_FILES_NOT_PERFORMED == "not_performed"
    assert "withheld_files_tracked_or_staged" not in report.facts


def test_no_git_command_of_the_preflight_names_a_dataset_path(tmp_path, repo, monkeypatch):
    calls = []
    real = pf.make_git_runner(repo)

    def recording(arguments):
        calls.append(list(arguments))
        return real(arguments)

    pf.run_preflight(full_inputs(tmp_path, repo, git=recording), **loaders(monkeypatch, repo))
    assert calls and not any("eval/" in a or "jsonl" in a for call in calls for a in call)
    assert not any(call[0] == "ls-files" and "--cached" in call for call in calls)


def test_the_report_contract_has_no_withheld_violation_reason_and_refuses_a_claimed_check():
    assert "WITHHELD_FILE_VIOLATION" not in r.ReasonCode.__members__
    assert "withheld_files_tracked_or_staged" not in {f.name for f in pf.fields(r.RagRunIdentity)}


# ---- 2. import locations -------------------------------------------------------------------------------------------------
def test_the_real_runtime_modules_resolve_under_the_repository():
    findings, _ = pf.check_import_locations(ROOT)
    assert findings == []


def test_location_findings_name_modules_never_paths(tmp_path):
    root = tmp_path / "repo"
    files = pf.runtime_files(ROOT)[0]
    for _, relative in files:
        (root / relative).parent.mkdir(parents=True, exist_ok=True)
        (root / relative).write_text("x")
    elsewhere = tmp_path / "site" / "x.py"
    elsewhere.parent.mkdir()
    elsewhere.write_text("x")
    first = [name for name, _ in files if name not in r.C11_RUNTIME_ARTIFACTS]
    table = {first[0]: str(elsewhere), first[1]: None, first[2]: "", first[3]: str(root / "unrelated_copy.py"),
             first[4]: str(root / pf.runtime_files(ROOT)[0][4][1]) + "c"}
    (root / "unrelated_copy.py").write_text("x")

    def locate(name):
        if name == first[5]:
            raise ImportError("secret " + str(elsewhere))
        return table.get(name, str(root / dict(files)[name]))

    findings, _ = pf.check_import_locations(root, locate)
    assert [(f.code, f.location) for f in findings] == [
        (pf.IMPORT_OUTSIDE_REPO, first[0]), (pf.IMPORT_UNRESOLVED, first[1]), (pf.IMPORT_UNRESOLVED, first[2]),
        (pf.IMPORT_WRONG_FILE, first[3]), (pf.IMPORT_WRONG_FILE, first[4]), (pf.IMPORT_UNRESOLVED, first[5])]
    assert str(tmp_path) not in repr(findings) and "secret" not in repr(findings)


@pytest.fixture()
def probe(tmp_path, monkeypatch):
    """A two-module package ``c11_probe`` as the whole runtime, and a stale copy of it outside the repository."""
    monkeypatch.setattr(pf, "C11_RUNTIME_MODULES", ("c11_probe", "c11_probe.mod"))
    monkeypatch.setattr(pf, "C11_RUNTIME_ARTIFACTS", ())
    trees = {}
    for label in ("repo", "site"):
        base = tmp_path / label
        (base / "c11_probe").mkdir(parents=True)
        (base / "c11_probe" / "__init__.py").write_text("")
        (base / "c11_probe" / "mod.py").write_text("VALUE = '" + label + "'\n")
        trees[label] = base
    yield trees
    for name in [n for n in sys.modules if n == "c11_probe" or n.startswith("c11_probe.")]:
        del sys.modules[name]
    importlib.invalidate_caches()


def test_a_normal_repository_import_passes(probe, monkeypatch):
    monkeypatch.syspath_prepend(str(probe["repo"]))
    importlib.invalidate_caches()
    assert pf.check_import_locations(probe["repo"])[0] == []


def test_a_stale_install_that_comes_first_on_the_path_is_refused(probe, monkeypatch):
    monkeypatch.syspath_prepend(str(probe["repo"]))
    monkeypatch.syspath_prepend(str(probe["site"]))  # the installed copy wins
    importlib.invalidate_caches()
    findings, _ = pf.check_import_locations(probe["repo"])
    assert {(f.code, f.location) for f in findings} == {(pf.IMPORT_OUTSIDE_REPO, "c11_probe"),
                                                       (pf.IMPORT_OUTSIDE_REPO, "c11_probe.mod")}


def test_a_module_already_imported_from_elsewhere_is_judged_by_where_it_was_loaded_from(probe, monkeypatch):
    monkeypatch.syspath_prepend(str(probe["site"]))
    importlib.invalidate_caches()
    importlib.import_module("c11_probe.mod")
    monkeypatch.syspath_prepend(str(probe["repo"]))  # too late: the loaded copy is what runs
    findings, _ = pf.check_import_locations(probe["repo"])
    assert {f.code for f in findings} == {pf.IMPORT_OUTSIDE_REPO} and len(findings) == 2


def run_probe(probe, pythonpath):
    """A fresh interpreter whose ``PYTHONPATH`` is ``pythonpath``; the probe package is the whole runtime."""
    script = (
        "import json, sys\n"
        "from pathlib import Path\n"
        "from app.rag.evaluation import rag_preflight as pf\n"
        "pf.C11_RUNTIME_MODULES = ('c11_probe', 'c11_probe.mod')\n"
        "pf.C11_RUNTIME_ARTIFACTS = ()\n"
        "found, _ = pf.check_import_locations(Path(sys.argv[1]))\n"
        "print(json.dumps(sorted((f.code, f.location) for f in found)))\n")
    env = {**os.environ, "PYTHONPATH": os.pathsep.join(str(p) for p in pythonpath), "PYTHONDONTWRITEBYTECODE": "1"}
    done = subprocess.run([sys.executable, "-c", script, str(probe["repo"])], cwd=ROOT, env=env, capture_output=True,
                          text=True, timeout=120, check=True)
    return json.loads(done.stdout.strip().splitlines()[-1])


def test_pythonpath_shadowing_is_refused_in_a_fresh_interpreter(probe):
    shadowed = run_probe(probe, [probe["site"], probe["repo"]])
    assert shadowed == [[pf.IMPORT_OUTSIDE_REPO, "c11_probe"], [pf.IMPORT_OUTSIDE_REPO, "c11_probe.mod"]]
    assert run_probe(probe, [probe["repo"], probe["site"]]) == []


def test_a_same_named_file_elsewhere_in_the_repository_is_the_wrong_file(probe, monkeypatch):
    other = probe["repo"] / "other"
    shutil.copytree(probe["repo"] / "c11_probe", other / "c11_probe")
    monkeypatch.syspath_prepend(str(other))
    importlib.invalidate_caches()
    findings, _ = pf.check_import_locations(probe["repo"])
    assert {f.code for f in findings} == {pf.IMPORT_WRONG_FILE}


def test_an_unimportable_module_is_unresolved_not_a_crash(probe):
    findings, _ = pf.check_import_locations(probe["repo"], pf._locate)  # nothing puts the probe on the path
    assert {f.code for f in findings} == {pf.IMPORT_UNRESOLVED}


# ---- 3. identity responsibilities ----------------------------------------------------------------------------------------
def test_environment_facts_record_python_and_dependency_versions_deterministically():
    versions = {name: f"{i}.0" for i, name in enumerate(pf.RELEVANT_DISTRIBUTIONS)}
    findings, facts = pf.collect_environment_facts(lambda name: versions[name], lambda: "3.12.4")
    assert findings == [] and facts["python_version"] == "3.12.4" and facts["dependency_versions"] == versions
    expected = hashlib.sha256(json.dumps(versions, sort_keys=True, separators=(",", ":")).encode()).hexdigest()
    assert facts["dependency_versions_sha256"] == expected
    assert pf.collect_environment_facts(lambda name: versions[name], lambda: "3.12.4")[1] == facts


def test_a_missing_dependency_is_a_finding_naming_only_the_distribution():
    def version_of(name):
        if name == "groq":
            raise pf.importlib.metadata.PackageNotFoundError(name)
        return "1"
    findings, facts = pf.collect_environment_facts(version_of, lambda: "3.12.4")
    assert findings == [pf.Finding(pf.DEPENDENCY_NOT_INSTALLED, "groq")] and "groq" not in facts["dependency_versions"]


def test_the_real_environment_reports_a_python_version():
    import platform
    assert pf.collect_environment_facts(lambda name: "1")[1]["python_version"] == platform.python_version()


def test_the_indexed_signature_string_is_deterministic_and_documented():
    assert pf.canonical_indexed_signature(["b", "a", "a"]) == '["a","b"]'
    assert pf.canonical_indexed_signature(["only"]) == '["only"]'
    assert pf.canonical_indexed_signature(("b", "a")) == pf.canonical_indexed_signature(["a", "b", "b"])
    assert pf.canonical_indexed_signature(["a,b"]) != pf.canonical_indexed_signature(["a", "b"])  # unambiguous
    assert pf.canonical_indexed_signature(["é"]) == '["é"]'
    for bad in ([], [""], [1], [None], ["a", 2]):
        with pytest.raises(pf.PreflightError) as exc:
            pf.canonical_indexed_signature(bad)
        assert exc.value.code == "INDEXED_SIGNATURE_INVALID"


def test_the_scratch_check_stores_the_canonical_indexed_signature_string():
    fake = FakeDatabase(identity_extra={"database_name": "scratch_x"})
    expectations, signatures = snapshot_expectations(fake)
    _, facts, _ = pf.check_scratch_database("scratch_x", expectations, run_query=fake)
    assert facts["indexed_signature"] == pf.canonical_indexed_signature(signatures) and type(facts["indexed_signature"]) is str


def test_runner_and_post_run_metadata_are_validated_and_separate():
    pf.RunnerMetadata("run-1", "2026-11-26T10:00:00Z")
    pf.PostRunMetadata("2026-11-26T11:00:00Z", H)
    for make in (lambda: pf.RunnerMetadata("", "2026-11-26T10:00:00Z"), lambda: pf.RunnerMetadata("a b", "2026-11-26T10:00:00Z"),
                 lambda: pf.RunnerMetadata("run-1", "2026-11-26 10:00:00"), lambda: pf.PostRunMetadata("x", H),
                 lambda: pf.PostRunMetadata("2026-11-26T11:00:00Z", "zz")):
        with pytest.raises(pf.PreflightError):
            make()
    assert {f.name for f in pf.fields(pf.RunnerMetadata)}.isdisjoint({f.name for f in pf.fields(pf.PostRunMetadata)})


def test_the_assembled_identity_is_complete_comes_from_the_three_sources_and_builds_a_valid_run_identity(
        tmp_path, repo, monkeypatch):
    report = passing_report(tmp_path, repo, monkeypatch)
    assert report.live_run_allowed, pf.format_report(report)
    runner = pf.RunnerMetadata("run-1", "2026-11-26T10:00:00Z")
    post = pf.PostRunMetadata("2026-11-26T11:00:00Z", "9" * 64)
    fields_ = pf.build_identity_fields(report, runner, post)
    assert set(fields_) == {f.name for f in pf.fields(r.RagRunIdentity)}
    assert (fields_["run_id"], fields_["started_at"]) == ("run-1", "2026-11-26T10:00:00Z")
    assert (fields_["finished_at"], fields_["corpus_fingerprint_after"]) == ("2026-11-26T11:00:00Z", "9" * 64)
    assert fields_["corpus_fingerprint_before"] == report.facts["corpus_fingerprint"] != fields_["corpus_fingerprint_after"]
    assert fields_["indexed_signature"] == report.facts["indexed_signature"] and fields_["withheld_files_check"] == "not_performed"
    assert fields_["python_version"] == "3.12.4" and fields_["git_commit"] == report.facts["git_commit"]
    identity_ = r.RagRunIdentity(**fields_)  # the real contract accepts it
    assert identity_.code_identity_sha256 == identity_of(repo)


def test_the_preflight_facts_hold_nothing_the_runner_or_the_end_of_the_run_owns(tmp_path, repo, monkeypatch):
    report = passing_report(tmp_path, repo, monkeypatch)
    assert {"run_id", "started_at", "finished_at", "corpus_fingerprint_after"}.isdisjoint(report.facts)


def test_no_identity_is_assembled_from_a_failed_or_deferred_preflight(tmp_path, repo, monkeypatch):
    runner = pf.RunnerMetadata("run-1", "2026-11-26T10:00:00Z")
    post = pf.PostRunMetadata("2026-11-26T11:00:00Z", H)
    failed = pf.run_preflight(full_inputs(tmp_path, repo), **loaders(monkeypatch, repo))
    for report in (failed, pf.PreflightReport((), (pf.DEFERRED_SNAPSHOT,), {}), None):
        with pytest.raises(pf.PreflightError) as exc:
            pf.build_identity_fields(report, runner, post)
        assert exc.value.code == "PREFLIGHT_NOT_PASSED"


def test_an_incomplete_fact_set_is_refused(tmp_path, repo, monkeypatch):
    report = passing_report(tmp_path, repo, monkeypatch)
    facts = {k: v for k, v in report.facts.items() if k != "python_version"}
    broken = pf.PreflightReport((), (), facts)
    with pytest.raises(pf.PreflightError) as exc:
        pf.build_identity_fields(broken, pf.RunnerMetadata("run-1", "2026-11-26T10:00:00Z"),
                                 pf.PostRunMetadata("2026-11-26T11:00:00Z", H))
    assert exc.value.code == "IDENTITY_FIELDS_INCOMPLETE"


def test_the_report_carries_the_runtime_identity_the_gate_compares_with(tmp_path, repo, monkeypatch):
    report = passing_report(tmp_path, repo, monkeypatch)
    assert report.runtime_identity is not None and report.runtime_identity.code_identity_sha256 == identity_of(repo)
    prep.collect_gate_files_sha256(repo)  # the digest the gate will compare
    assert report.gate_files_sha256 == prep.collect_gate_files_sha256(repo)


# ---- 5. expectations loader ------------------------------------------------------------------------------------------------
@pytest.fixture()
def spot(tmp_path):
    repo = tmp_path / "repo"
    repo.mkdir()
    outside = tmp_path / "outside"
    outside.mkdir()
    data = json.dumps(expectation_data()).encode()
    path = outside / "expectations.json"
    path.write_bytes(data)
    return SimpleNamespace(repo=repo, outside=outside, path=path, data=data, sha=sha(data), tmp=tmp_path)


def code_of(call):
    with pytest.raises(pf.PreflightError) as exc:
        call()
    return exc.value.code


def test_a_pinned_file_outside_the_repository_loads(spot):
    expectations = pf.load_expectations(spot.path, spot.sha, spot.repo)
    assert expectations.git_commit == COMMIT and expectations.indexed_signatures == ("sig",)


def test_the_hash_is_verified_before_the_file_is_parsed(spot, monkeypatch):
    def forbidden(*_a, **_k):
        raise AssertionError("parsed before the hash was verified")
    monkeypatch.setattr(pf.json, "loads", forbidden)
    assert code_of(lambda: pf.load_expectations(spot.path, "0" * 64, spot.repo)) == pf.EXPECTATIONS_INVALID


def test_a_matching_hash_with_an_invalid_schema_or_unknown_field_is_refused(spot):
    for body in (dict(expectation_data(), extra=1), {**expectation_data(), "format": "x"}):
        data = json.dumps(body).encode()
        spot.path.write_bytes(data)
        assert code_of(lambda: pf.load_expectations(spot.path, sha(data), spot.repo)) == pf.EXPECTATIONS_INVALID


def test_the_path_must_be_absolute_outside_the_repository_and_outside_every_git_work_tree(spot):
    assert code_of(lambda: pf.load_expectations("expectations.json", spot.sha, spot.repo)) == pf.EXPECTATIONS_PATH_INVALID
    assert code_of(lambda: pf.load_expectations(None, spot.sha, spot.repo)) == pf.EXPECTATIONS_PATH_INVALID
    inside = spot.repo / "expectations.json"
    inside.write_bytes(spot.data)
    assert code_of(lambda: pf.load_expectations(inside, spot.sha, spot.repo)) == pf.EXPECTATIONS_INSIDE_REPO
    other = spot.tmp / "other_tree"
    (other / ".git").mkdir(parents=True)
    (other / "expectations.json").write_bytes(spot.data)
    assert code_of(lambda: pf.load_expectations(other / "expectations.json", spot.sha, spot.repo)) == pf.EXPECTATIONS_INSIDE_GIT
    (spot.tmp / "wt").mkdir()
    (spot.tmp / "wt" / ".git").write_text("gitdir: /elsewhere")  # a linked worktree has a .git file
    (spot.tmp / "wt" / "e.json").write_bytes(spot.data)
    assert code_of(lambda: pf.load_expectations(spot.tmp / "wt" / "e.json", spot.sha, spot.repo)) == pf.EXPECTATIONS_INSIDE_GIT


def test_a_missing_directory_or_oversized_file_is_refused(spot):
    assert code_of(lambda: pf.load_expectations(spot.outside / "gone.json", spot.sha, spot.repo)) == pf.EXPECTATIONS_UNREADABLE
    assert code_of(lambda: pf.load_expectations(spot.outside, spot.sha, spot.repo)) == pf.EXPECTATIONS_PATH_INVALID
    big = spot.outside / "big.json"
    big.write_bytes(b" " * (pf.EXPECTATIONS_MAX_BYTES + 1))
    assert code_of(lambda: pf.load_expectations(big, sha(big.read_bytes()), spot.repo)) == pf.EXPECTATIONS_PATH_INVALID


@pytest.mark.skipif(os.name == "nt", reason="symbolic links need privileges on Windows")
def test_a_link_is_refused(spot):
    link = spot.outside / "link.json"
    link.symlink_to(spot.path)
    assert code_of(lambda: pf.load_expectations(link, spot.sha, spot.repo)) == pf.EXPECTATIONS_PATH_INVALID


def test_the_loader_never_puts_file_content_or_secrets_in_an_error(spot):
    body = expectation_data()
    body["model"] = CANARY_KEY
    body["unexpected_field_" + CANARY_TEXT.replace(" ", "_")] = 1
    data = json.dumps(body).encode()
    spot.path.write_bytes(data)
    with pytest.raises(pf.PreflightError) as exc:
        pf.load_expectations(spot.path, sha(data), spot.repo)
    shown = repr(exc.value) + str(exc.value) + str(exc.value.__cause__) + str(exc.value.__context__)
    assert CANARY_KEY not in shown and CANARY_TEXT.replace(" ", "_") not in shown and str(spot.path) not in shown


def test_the_loader_does_not_invent_approved_values():
    source = (ROOT / "app/rag/evaluation/rag_preflight.py").read_text(encoding="utf-8")
    assert "snapshot_fingerprint=" not in source.split("def load_expectations")[1].split("# ----")[0]
    assert not any(token in source for token in ("3e11dedc", "f6a517c6"))  # no fingerprint copied from any snapshot


# ---- 6. unexpected collaborator failures become sanitized findings ------------------------------------------------
class Boom(RuntimeError):
    pass


def boom():
    raise Boom(f"{CANARY_KEY} {CANARY_TEXT} eval/dataset/gold postgresql://u:{CANARY_KEY}@h/d")


def test_every_collaborator_failure_becomes_a_stable_finding_without_any_detail(tmp_path, repo, monkeypatch):
    def broken_git(_arguments):
        boom()

    def broken_locate(_name):
        boom()

    def broken_query(_sql):
        boom()

    options = loaders(monkeypatch, repo)
    options["load_binding"] = lambda root: boom()
    options["environment"] = boom
    inputs = full_inputs(tmp_path, repo, git=broken_git, run_query=broken_query, embedder_signature="emb")
    report = pf.run_preflight(inputs, collect_identity=lambda root: boom(), **{**options, "locate": broken_locate})
    found = {(f.code, f.location) for f in report.findings}
    assert {(pf.CHECK_FAILED, "runtime_identity"), (pf.CHECK_FAILED, "dataset"), (pf.CHECK_FAILED, "environment"),
            (pf.CHECK_FAILED, "scratch_database")} <= found
    shown = repr(report) + pf.format_report(report) + json.dumps(dict(report.facts), default=str)
    for secret in (CANARY_KEY, CANARY_TEXT, "gold", "postgresql", "Boom"):
        assert secret not in shown


def test_a_failure_in_one_collaborator_does_not_stop_the_other_checks(tmp_path, repo, monkeypatch):
    options = loaders(monkeypatch, repo)
    options["environment"] = boom
    report = pf.run_preflight(full_inputs(tmp_path, repo), **options)
    assert pf.Finding(pf.CHECK_FAILED, "environment") in report.findings
    assert report.facts["git_commit"] and report.facts["evidence_directory_state"] == "absent" and report.facts["backup_id"]


def test_git_runner_failures_other_than_the_expected_ones_are_sanitized_too(tmp_path, repo, monkeypatch):
    def broken_git(_arguments):
        raise Boom(CANARY_KEY)
    report = pf.run_preflight(full_inputs(tmp_path, repo, git=broken_git), **loaders(monkeypatch, repo))
    assert pf.Finding(pf.CHECK_FAILED, "git_identity") in report.findings and CANARY_KEY not in repr(report)


def test_an_interrupt_is_not_swallowed(tmp_path, repo, monkeypatch):
    options = loaders(monkeypatch, repo)

    def interrupt():
        raise KeyboardInterrupt

    options["environment"] = interrupt
    with pytest.raises(KeyboardInterrupt):
        pf.run_preflight(full_inputs(tmp_path, repo), **options)


# =============================================================================================== follow-up: gate files
def test_the_git_check_records_the_digest_of_the_gate_files_from_their_committed_blobs(repo):
    findings, facts = check(repo)
    assert findings == [] and facts["gate_files_sha256"] == prep.collect_gate_files_sha256(repo)


def test_a_tampered_gate_file_is_refused_and_the_recorded_digest_is_the_committed_one(repo):
    committed = prep.collect_gate_files_sha256(repo)
    victim = repo / pf.GATE_FILES[1]
    victim.write_bytes(victim.read_bytes() + b"\n# tampered\n")
    findings, facts = check(repo)
    assert (pf.RUNTIME_FILE_MODIFIED, pf.GATE_FILES[1]) in codes(findings)
    assert facts["gate_files_sha256"] == committed != prep.collect_gate_files_sha256(repo)  # the gate would refuse


def test_an_untracked_gate_file_has_no_digest(repo):
    run_git(repo, "rm", "-q", "--cached", pf.GATE_FILES[0])
    findings, facts = check(repo)
    assert (pf.RUNTIME_FILE_UNTRACKED, pf.GATE_FILES[0]) in codes(findings) and "gate_files_sha256" not in facts


def test_a_passing_preflight_always_carries_the_digest_and_one_without_it_cannot_pass(tmp_path, repo, monkeypatch):
    report = passing_report(tmp_path, repo, monkeypatch)
    assert report.live_run_allowed and report.gate_files_sha256 == prep.collect_gate_files_sha256(repo)
    runner = pf.RunnerMetadata("run-1", "2026-11-26T10:00:00Z")
    post = pf.PostRunMetadata("2026-11-26T11:00:00Z", H)
    assert "gate_files_sha256" not in pf.build_identity_fields(report, runner, post)  # not an identity field

    real_check = pf.check_git_identity

    def without_digest(*args, **kwargs):
        found, facts = real_check(*args, **kwargs)
        return found, {k: v for k, v in facts.items() if k != "gate_files_sha256"}

    monkeypatch.setattr(pf, "check_git_identity", without_digest)
    # the same fully satisfied inputs, with the digest dropped from the git check, must not pass
    second = tmp_path / "second"
    second.mkdir()
    stripped = passing_report(second, repo, monkeypatch)
    assert stripped.findings == (pf.Finding(pf.GATE_FILES_UNVERIFIED),) and stripped.gate_files_sha256 is None
    assert not stripped.live_run_allowed
    with pytest.raises(pf.PreflightError) as exc:
        pf.build_identity_fields(stripped, runner, post)
    assert exc.value.code == "PREFLIGHT_NOT_PASSED"


def test_the_preflight_and_the_gate_apply_the_same_origin_rule_and_codes():
    assert (pf.IMPORT_UNRESOLVED, pf.IMPORT_OUTSIDE_REPO, pf.IMPORT_WRONG_FILE) == (
        prep.IMPORT_UNRESOLVED, prep.IMPORT_OUTSIDE_REPO, prep.IMPORT_WRONG_FILE)
    assert pf.GATE_FILES is r.C11_GATE_FILES


# =============================================================================================== follow-up: Windows paths
def windows_ops(mapping):
    """The ``ntpath`` functions with a ``realpath`` that follows ``mapping`` (an alias prefix -> its real target), the way
    ``GetFinalPathNameByHandle`` resolves a junction, an 8.3 short name, a ``subst`` or a mapped drive. Case is kept as the
    "disk" holds it, so a case-only difference exercises ``normcase``."""
    table = {ntpath.normcase(alias): target for alias, target in mapping.items()}

    def realpath(path):
        path = ntpath.normpath(path)
        low = ntpath.normcase(path)
        if low.startswith("\\\\?\\") and not low.startswith("\\\\?\\unc"):
            path, low = path[4:], low[4:]  # the extended-length prefix is stripped by realpath
        for alias in sorted(table, key=len, reverse=True):
            if low == alias or low.startswith(alias + "\\"):
                return ntpath.normpath(table[alias] + path[len(alias):])
        return path

    return cap.PathOps(lambda text: PureWindowsPath(text).is_absolute(), realpath, ntpath.abspath, ntpath.normcase,
                       ntpath.commonpath)


WINDOWS = windows_ops({
    "E:\\Link": "E:\\Real",                          # a junction or directory symbolic link
    "E:\\EVIDEN~1": "E:\\Evidence",                  # an 8.3 short name
    "X:": "E:\\Projects\\Documind",                 # ``subst X: E:\Projects\Documind``
    "Z:": "\\\\server\\share",                      # a mapped network drive
    "E:\\Casey": "E:\\casey",                        # on-disk case differs from the case that was typed
})


def windows_clean(path):
    return cap.clean_absolute(path, WINDOWS)


def test_an_ordinary_canonical_windows_path_is_accepted_in_any_case():
    # (Win32 collapses ``..`` lexically before the file system sees it, so ``E:\\Link\\..\\run1`` is ``E:\\run1``)
    for ok in ("E:\\Evidence\\run1", "e:\\evidence\\RUN1", "E:\\Evidence\\run1\\..\\run2", "E:\\Casey\\run1",
               "E:\\Link\\..\\run1"):
        assert windows_clean(ok) is not None, ok


def test_junctions_short_names_subst_and_mapped_drives_are_refused_not_repaired():
    for refused in ("E:\\Link\\run1", "E:\\Link", "E:\\EVIDEN~1\\run1", "X:\\run1", "Z:\\run1"):
        assert windows_clean(refused) is None, refused


def test_relative_drive_relative_rooted_and_malformed_windows_paths_are_refused():
    for refused in ("run1", "E:run1", "\\Evidence\\run1", "", 7, None, b"E:\\x"):
        assert windows_clean(refused) is None, refused


def test_the_extended_length_prefix_is_refused():
    assert windows_clean("\\\\?\\E:\\Evidence\\run1") is None


def test_containment_resolves_both_sides_before_comparing():
    repo = "X:\\"  # the repository mounted through a subst drive
    assert cap.resolved_inside("E:\\Projects\\Documind\\ev", repo, WINDOWS)
    assert cap.resolved_inside("e:\\PROJECTS\\documind\\ev", "E:\\Projects\\Documind", WINDOWS)
    assert cap.resolved_inside("E:\\Projects\\Documind", "E:\\Projects\\Documind", WINDOWS)
    assert not cap.resolved_inside("E:\\Evidence\\run1", repo, WINDOWS)
    assert not cap.resolved_inside("E:\\Projects\\Documind-v4\\x", "E:\\Projects\\Documind", WINDOWS)  # a sibling prefix
    assert not cap.resolved_inside("D:\\Evidence", "E:\\Projects\\Documind", WINDOWS)  # another drive
    assert cap.resolved_inside("E:\\Link\\x", "E:\\Real", WINDOWS)  # a junction into the repository is inside it
    assert not cap.resolved_inside("\\\\server\\share\\x", "E:\\Projects", WINDOWS)  # UNC vs a drive letter


def test_same_resolved_file_follows_the_same_resolution():
    assert cap.same_resolved_file("X:\\app\\m.py", "E:\\Projects\\Documind\\app\\m.py", WINDOWS)
    assert cap.same_resolved_file("E:\\PROJECTS\\documind\\APP\\m.py", "E:\\Projects\\Documind\\app\\m.py", WINDOWS)
    assert not cap.same_resolved_file("E:\\Projects\\Documind\\app\\m.py", "E:\\Projects\\Documind\\app\\n.py", WINDOWS)


def test_the_host_helpers_refuse_what_cannot_be_resolved():
    assert cap.clean_absolute("\0bad") is None and cap.clean_absolute("/abs/with\0nul") is None
    assert not cap.resolved_inside("/a\0b", "/a") and not cap.same_resolved_file("/a\0b", "/a")


def test_the_host_path_functions_keep_the_documented_behaviour(tmp_path):
    ordinary = tmp_path / "ev" / "run1"
    (tmp_path / "ev").mkdir()
    assert cap.clean_absolute(ordinary) == ordinary and cap.clean_absolute(str(ordinary)) == ordinary
    assert cap.clean_absolute("relative/dir") is None


def test_the_evidence_check_uses_the_shared_helper_and_keeps_its_codes(tmp_path):
    (tmp_path / "repo").mkdir()
    assert pf.check_evidence_directory("not/absolute", tmp_path / "repo")[0] == [pf.Finding(pf.EVIDENCE_PATH_INVALID)]
    assert pf.check_backup("not/absolute", tmp_path / "repo", make_expectations_obj())[0] == [pf.Finding(pf.BACKUP_PATH_INVALID)]


def make_expectations_obj():
    return pf.parse_expectations(json.dumps(expectation_data()).encode(), sha(json.dumps(expectation_data()).encode()))


# =============================================================================================== follow-up: provenance note
def test_the_provenance_note_covers_every_expectation_and_holds_no_value():
    import re
    text = (ROOT / "docs" / "evaluation" / "c11_expectations_provenance.md").read_text(encoding="utf-8")
    body = expectation_data()
    required = {"git_commit", "freeze_record_sha256", "model", "daily_token_limit", "system_prompt_sha256",
                *body["scratch_database"], "id", "sha256", "size_bytes",
                *body["classifier"]}
    missing = sorted(name for name in required if name not in text)
    assert not missing, missing
    assert "V3" in text and "V4" in text and "draft_ai" in text
    assert not re.search(r"\b[0-9a-f]{40}\b", text) and not re.search(r"\b[0-9a-f]{64}\b", text)  # no approved value is written
