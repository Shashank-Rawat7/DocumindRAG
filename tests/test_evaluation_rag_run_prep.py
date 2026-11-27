"""C11 runner preparation: identity collection, Question -> EvalQuestion mapping, driver construction (offline).

No database, provider or dataset file is touched; questions are synthetic. Run focused:
    pytest tests/test_evaluation_rag_run_prep.py --noconftest
The Hindi and Romanized Hindi patterns are AI drafts; the classifier is not frozen.
"""
import ast
import importlib
import importlib.util
import json
import sys
from contextlib import contextmanager
from pathlib import Path
from types import SimpleNamespace

import pytest
from pydantic import SecretStr

from app.core.chat_config import MAX_REQUEST_RESERVATION, ChatSettings
from app.rag.evaluation import rag_abstention as a
from app.rag.evaluation import rag_capture as cap
from app.rag.evaluation import rag_driver as d
from app.rag.evaluation import rag_report as r
from app.rag.evaluation import rag_run_prep as p
from app.rag.evaluation.report import hash_source_bytes
from app.rag.evaluation.schema import Question
from tests import test_evaluation_rag_report as t

SECRET_TEXT = "UNIQUE-QUESTION-TEXT-7f3a"
IDENT = p.collect_runtime_identity()  # the identity a preflight would have verified
GATE = p.collect_gate_files_sha256()  # the digest of the preflight files it would have recorded


def make_question(qid="q01", answerable=True, split="dev", text="a question", lang="en"):
    return Question(question_id=qid, split=split, answerable=answerable, question=text, query_language=lang,
                    author_type="human", hindi_reviewed=False)


# ---- runtime identity -----------------------------------------------------------------------------------------
def test_collects_every_listed_module_and_artifact_with_the_e2_hash_method():
    ident = p.collect_runtime_identity()
    names = [h.module for h in ident.runtime_module_hashes]
    assert names == [*r.C11_RUNTIME_MODULES, *r.C11_RUNTIME_ARTIFACTS]
    for h in ident.runtime_module_hashes:
        path = p.REPO_ROOT / (h.module.replace(".", "/") + ".py" if "/" not in h.module else h.module)
        if not path.exists():
            path = p.REPO_ROOT / h.module.replace(".", "/") / "__init__.py"
        assert h.sha256 == hash_source_bytes(path.read_bytes()), h.module
    assert ident.code_identity_sha256 == r.combine_module_hashes(ident.runtime_module_hashes)


def test_classifier_metadata_is_populated_and_approved():
    ident = p.collect_runtime_identity()
    assert (ident.classifier_version, ident.normalization_version) == ("c11-abstain-1.1.0", "norm-v1")
    assert ident.pattern_table_sha256 == a.pattern_table_sha256() and len(ident.pattern_table_sha256) == 64
    assert ident.review_status == "reviewed_approved"  # the owner-approved shipped table; nothing here edits it
    assert p.collect_runtime_identity() == ident  # deterministic


def test_identity_fields_build_a_valid_run_identity():
    ident = p.collect_runtime_identity()
    run_identity = t.identity(**ident.identity_fields())
    assert run_identity.classifier_metadata_complete
    assert run_identity.code_identity_sha256 == ident.code_identity_sha256
    assert set(ident.identity_fields()) == {"runtime_module_hashes", "code_identity_sha256", "classifier_version",
                                            "pattern_table_sha256", "normalization_version"}


def copy_tree(tmp_path, crlf=False):
    root = tmp_path / "repo"
    files = [p.REPO_ROOT / (m.replace(".", "/") + ".py") for m in r.C11_RUNTIME_MODULES
             if (p.REPO_ROOT / (m.replace(".", "/") + ".py")).exists()]
    files += [p.REPO_ROOT / m.replace(".", "/") / "__init__.py" for m in r.C11_RUNTIME_MODULES
              if (p.REPO_ROOT / m.replace(".", "/") / "__init__.py").exists()]
    files += [p.REPO_ROOT / rel for rel in r.C11_RUNTIME_ARTIFACTS]
    for source in files:
        target = root / source.relative_to(p.REPO_ROOT)
        target.parent.mkdir(parents=True, exist_ok=True)
        data = source.read_bytes()
        target.write_bytes(data.replace(b"\n", b"\r\n") if crlf and b"\r\n" not in data else data)
    return root


def test_copy_with_other_line_endings_has_the_same_identity(tmp_path):
    assert p.collect_runtime_identity(copy_tree(tmp_path, crlf=True)) == p.collect_runtime_identity()


def test_a_changed_module_changes_the_combined_identity(tmp_path):
    root = copy_tree(tmp_path)
    target = root / "app/rag/evaluation/rag_abstention.py"
    target.write_bytes(target.read_bytes() + b"# changed\n")
    changed = p.collect_runtime_identity(root)
    assert changed.code_identity_sha256 != p.collect_runtime_identity().code_identity_sha256
    assert changed.pattern_table_sha256 == a.pattern_table_sha256()


def test_a_pattern_table_that_differs_from_the_loaded_one_is_refused(tmp_path):
    root = copy_tree(tmp_path)
    table = root / r.C11_RUNTIME_ARTIFACTS[0]
    raw = json.loads(table.read_text(encoding="utf-8"))
    raw["lexicons"]["NEG_HI"].append("कभी नहीं")
    table.write_text(json.dumps(raw, ensure_ascii=False), encoding="utf-8")
    with pytest.raises(p.RunPrepError) as exc:
        p.collect_runtime_identity(root)
    assert exc.value.code == "PATTERN_TABLE_MISMATCH"


def test_a_review_status_edit_does_not_trip_the_table_check(tmp_path):
    root = copy_tree(tmp_path)
    table = root / r.C11_RUNTIME_ARTIFACTS[0]
    raw = json.loads(table.read_text(encoding="utf-8"))
    raw["review_status"] = "human_reviewed"
    table.write_text(json.dumps(raw, ensure_ascii=False), encoding="utf-8")
    ident = p.collect_runtime_identity(root)  # the canonical hash excludes review status; the file hash still changes
    assert ident.pattern_table_sha256 == a.pattern_table_sha256()
    assert ident.code_identity_sha256 != p.collect_runtime_identity().code_identity_sha256


@pytest.mark.parametrize("victim", ["app/rag/evaluation/rag_driver.py", "app/rag/evaluation/rag_abstention_patterns.json"])
def test_a_missing_file_is_refused(tmp_path, victim):
    root = copy_tree(tmp_path)
    (root / victim).unlink()
    with pytest.raises(p.RunPrepError) as exc:
        p.collect_runtime_identity(root)
    assert exc.value.code == "RUNTIME_FILE_MISSING"


# ---- question mapping -----------------------------------------------------------------------------------------
def test_mapping_preserves_order_text_language_and_sets_the_section():
    qs = [make_question("q02", True, text="t2", lang="hi"), make_question("q01", False, text="t1", lang="en")]
    items = p.to_eval_questions(qs)
    assert [i.question_id for i in items] == ["q02", "q01"]  # input (file) order, not sorted
    assert [i.section for i in items] == [r.Section.ANSWERABLE, r.Section.UNANSWERABLE]
    assert [(i.question, i.query_language) for i in items] == [("t2", "hi"), ("t1", "en")]
    assert all(isinstance(i, d.EvalQuestion) for i in items)


def test_mapping_checks_counts_when_asked():
    qs = [make_question(f"q{i:02d}", answerable=i <= 26) for i in range(1, 37)]
    items = p.to_eval_questions(qs, expected_answerable=26, expected_unanswerable=10)
    assert len(items) == 36
    with pytest.raises(p.RunPrepError) as exc:
        p.to_eval_questions(qs, expected_answerable=25, expected_unanswerable=11)
    assert exc.value.code == "QUESTION_COUNTS"


@pytest.mark.parametrize("bad,code", [
    ([make_question(split="test")], "QUESTION_SPLIT"),
    ([make_question(split="audit")], "QUESTION_SPLIT"),
    ([make_question(text="   ")], "QUESTION_INVALID"),
    ([make_question(lang="")], "QUESTION_INVALID"),
    ([make_question("q01"), make_question("q01", False)], "QUESTION_DUPLICATE"),
    ([], "QUESTIONS_EMPTY"),
    (["not a question"], "QUESTION_TYPE"),
])
def test_mapping_refusals(bad, code):
    with pytest.raises(p.RunPrepError) as exc:
        p.to_eval_questions(bad)
    assert exc.value.code == code


def test_refusals_never_contain_the_question_text():
    for bad in (make_question(split="test", text=SECRET_TEXT), make_question(lang=" ", text=SECRET_TEXT)):
        with pytest.raises(p.RunPrepError) as exc:
            p.to_eval_question(bad)
        assert SECRET_TEXT not in str(exc.value) and SECRET_TEXT not in repr(exc.value)


def test_mapping_reads_only_the_five_allowed_question_fields():
    tree = ast.parse(Path(p.__file__).read_text(encoding="utf-8"))
    func = next(n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == "to_eval_question")
    attrs = {n.attr for n in ast.walk(func) if isinstance(n, ast.Attribute)
             and isinstance(n.value, ast.Name) and n.value.id == "question"}
    assert attrs <= {"question_id", "split", "answerable", "question", "query_language"}


def test_module_names_no_dataset_file_and_opens_no_database_or_provider():
    text = Path(p.__file__).read_text(encoding="utf-8")
    for forbidden in ("dev.jsonl", "test.jsonl", "audit.jsonl", "sqlalchemy", "groq", "create_engine", "subprocess"):
        assert forbidden not in text


# ---- driver construction --------------------------------------------------------------------------------------
SETTINGS = ChatSettings(groq_api_key=SecretStr("not-a-real-key"), daily_token_limit=10_000_000, model="m")


class FakeSessions:
    def __init__(self, database="documind_c11_scratch"):
        self.database = database

    @contextmanager
    def _session(self):
        yield SimpleNamespace(get_bind=lambda: SimpleNamespace(url=SimpleNamespace(database=self.database)))

    def __call__(self):
        return self._session()


def driver_arguments(tmp_path, **over):
    base = {"session_factory": FakeSessions(), "owner_id": 1, "inner_provider": object(), "embedder": object(),
            "settings": SETTINGS, "evidence_dir": tmp_path / "evidence", "run_id": "run-1", "corpus_keys": {}}
    base.update(over)
    return base


def test_driver_is_built_with_the_real_classifier(tmp_path):
    driver = p.build_run_driver(preflight_identity=IDENT, preflight_gate_files_sha256=GATE, **driver_arguments(tmp_path))
    try:
        assert driver._annotate is a.annotate
        assert driver.provider.call_cap == cap.PROVIDER_CALL_CAP == 48
    finally:
        driver.close()


def test_a_different_annotator_is_refused(tmp_path):
    with pytest.raises(p.RunPrepError) as exc:
        p.build_run_driver(preflight_identity=IDENT, preflight_gate_files_sha256=GATE, annotate=lambda text, n: None, **driver_arguments(tmp_path))
    assert exc.value.code == "ANNOTATOR_FIXED" and not (tmp_path / "evidence").exists()


def test_driver_guards_still_apply(tmp_path):
    with pytest.raises(d.DriverError):
        p.build_run_driver(preflight_identity=IDENT, preflight_gate_files_sha256=GATE, **driver_arguments(tmp_path, session_factory=FakeSessions("documind_db")))
    with pytest.raises(ValueError):  # the approved cap of 48 cannot be raised
        p.build_run_driver(preflight_identity=IDENT, preflight_gate_files_sha256=GATE, **driver_arguments(tmp_path, call_cap=49))
    inside_git = Path(p.REPO_ROOT) / "tests" / "_never_created_evidence"
    with pytest.raises(cap.EvidenceError):
        p.build_run_driver(preflight_identity=IDENT, preflight_gate_files_sha256=GATE, **driver_arguments(tmp_path, evidence_dir=inside_git))
    assert not inside_git.exists()


def test_the_approved_run_budget_is_unchanged():
    assert p.C11_RUN_TOKEN_BUDGET == 217_152 == cap.PROVIDER_CALL_CAP * MAX_REQUEST_RESERVATION


# ---- the identity gate that binds the preflight to execution ----------------------------------------------------------
class CountingCollector:
    def __init__(self, *results):
        self.results = list(results)
        self.calls = 0

    def __call__(self, root):
        self.calls += 1
        item = self.results.pop(0) if len(self.results) > 1 else self.results[0]
        if isinstance(item, BaseException):
            raise item
        return item


def test_the_gate_passes_for_the_identity_the_preflight_verified_and_remembers_it():
    collector = CountingCollector(IDENT)
    gate = p.PreflightIdentityGate(IDENT, GATE, collect=collector)
    gate.verify()
    gate.verify()
    assert collector.calls == 1


def test_the_gate_with_the_real_collector_accepts_the_unchanged_repository():
    p.PreflightIdentityGate(IDENT, GATE).verify()


def test_a_changed_runtime_file_refuses_execution(tmp_path):
    root = copy_tree(tmp_path)
    expected = p.collect_runtime_identity(root)
    victim = root / "app/rag/evaluation/rag_run_controls.py"
    victim.write_bytes(victim.read_bytes() + b"\n# changed after the preflight\n")
    with pytest.raises(p.RunPrepError) as exc:
        p.PreflightIdentityGate(expected, GATE, root).verify()
    assert exc.value.code == "IDENTITY_CHANGED"


def test_a_changed_classifier_review_status_refuses_execution(tmp_path):
    root = copy_tree(tmp_path)
    expected = p.collect_runtime_identity(root)
    table = root / r.C11_RUNTIME_ARTIFACTS[0]
    text = table.read_text(encoding="utf-8")
    assert text.count('"review_status": "reviewed_approved"') == 1  # the shipped table is approved: really make it a draft
    table.write_text(text.replace('"review_status": "reviewed_approved"', '"review_status": "draft_ai"'), encoding="utf-8")
    assert '"review_status": "draft_ai"' in table.read_text(encoding="utf-8")
    with pytest.raises(p.RunPrepError) as exc:
        p.PreflightIdentityGate(expected, GATE, root).verify()
    assert exc.value.code == "IDENTITY_CHANGED"


@pytest.mark.parametrize("failure", [OSError("secret path"), RuntimeError("boom"), p.RunPrepError("RUNTIME_FILE_MISSING")])
def test_an_identity_that_cannot_be_collected_refuses_execution_without_a_detail(failure):
    gate = p.PreflightIdentityGate(IDENT, GATE, collect=CountingCollector(failure))
    with pytest.raises(p.RunPrepError) as exc:
        gate.verify()
    assert exc.value.code == "IDENTITY_UNVERIFIABLE" and "secret" not in str(exc.value) and exc.value.__cause__ is None


def test_a_failed_gate_stays_failed_even_if_the_files_are_restored():
    collector = CountingCollector(RuntimeError("x"), IDENT)
    gate = p.PreflightIdentityGate(IDENT, GATE, collect=collector)
    for _ in range(3):
        with pytest.raises(p.RunPrepError):
            gate.verify()
    assert collector.calls == 1


def test_the_gate_needs_a_runtime_identity():
    for bad in (None, "x", {}):
        with pytest.raises(p.RunPrepError) as exc:
            p.PreflightIdentityGate(bad, GATE)
        assert exc.value.code == "PREFLIGHT_IDENTITY_REQUIRED"


def test_the_factory_requires_the_preflight_identity_and_wires_the_gate_into_driver_and_provider(tmp_path):
    with pytest.raises(TypeError):
        p.build_run_driver(**driver_arguments(tmp_path))
    with pytest.raises(p.RunPrepError) as exc:
        p.build_run_driver(preflight_identity="not an identity", preflight_gate_files_sha256=GATE, **driver_arguments(tmp_path))
    assert exc.value.code == "PREFLIGHT_IDENTITY_REQUIRED" and not (tmp_path / "evidence").exists()
    driver = p.build_run_driver(preflight_identity=IDENT, preflight_gate_files_sha256=GATE, **driver_arguments(tmp_path))
    try:
        assert isinstance(driver._execution_gate, p.PreflightIdentityGate)
        assert driver.provider._execution_gate is driver._execution_gate
    finally:
        driver.close()


def test_a_second_gate_cannot_be_supplied_through_the_factory(tmp_path):
    with pytest.raises(p.RunPrepError) as exc:
        p.build_run_driver(preflight_identity=IDENT, preflight_gate_files_sha256=GATE, **driver_arguments(tmp_path, execution_gate=object()))
    assert exc.value.code == "GATE_FIXED" and not (tmp_path / "evidence").exists()


# ---- the digest of the preflight's own files -----------------------------------------------------------------------
def copy_gate_files(tmp_path, crlf=False):
    root = tmp_path / "gate_repo"
    for relative in r.C11_GATE_FILES:
        target = root / relative
        target.parent.mkdir(parents=True, exist_ok=True)
        data = (p.REPO_ROOT / relative).read_bytes()
        target.write_bytes(data.replace(b"\n", b"\r\n") if crlf and b"\r\n" not in data else data)
    return root


def test_the_gate_files_are_the_preflight_and_its_dataset_gate_and_outside_the_code_identity():
    assert r.C11_GATE_FILES == ("app/rag/evaluation/freeze_binding.py", "app/rag/evaluation/rag_preflight.py",
                                "app/rag/evaluation/rag_runner.py", "app/rag/evaluation/runner_inputs.py")
    assert not {"app.rag.evaluation.rag_preflight", "app.rag.evaluation.runner_inputs",
                "app.rag.evaluation.freeze_binding", "app.rag.evaluation.rag_runner"} & set(r.C11_RUNTIME_MODULES)


def test_the_gate_digest_is_deterministic_line_ending_independent_and_per_file(tmp_path):
    root = copy_gate_files(tmp_path)
    digest = p.collect_gate_files_sha256(root)
    assert digest == p.collect_gate_files_sha256(root) == GATE
    assert p.collect_gate_files_sha256(copy_gate_files(tmp_path / "crlf", crlf=True)) == digest
    for relative in r.C11_GATE_FILES:
        path = root / relative
        original = path.read_bytes()
        path.write_bytes(original + b"\n# tampered\n")
        assert p.collect_gate_files_sha256(root) != digest, relative
        path.write_bytes(original)
    (root / r.C11_GATE_FILES[1]).unlink()
    with pytest.raises(p.RunPrepError) as exc:
        p.collect_gate_files_sha256(root)
    assert exc.value.code == "RUNTIME_FILE_MISSING"


# ---- one origin rule -----------------------------------------------------------------------------------------------
def test_origin_problem_distinguishes_missing_outside_and_wrong(tmp_path):
    root = tmp_path / "repo"
    (root / "pkg").mkdir(parents=True)
    expected = root / "pkg" / "m.py"
    expected.write_text("x")
    other = root / "pkg" / "other.py"
    other.write_text("x")
    elsewhere = tmp_path / "site" / "m.py"
    elsewhere.parent.mkdir()
    elsewhere.write_text("x")
    assert p.origin_problem(str(expected), root, expected) is None
    assert p.origin_problem(str(root / "pkg" / ".." / "pkg" / "m.py"), root, expected) is None
    for bad in (None, "", 5, b"x"):
        assert p.origin_problem(bad, root, expected) == p.IMPORT_UNRESOLVED
    assert p.origin_problem(str(elsewhere), root, expected) == p.IMPORT_OUTSIDE_REPO
    assert p.origin_problem(str(other), root, expected) == p.IMPORT_WRONG_FILE
    assert p.origin_problem(str(root / "pkg" / "m.pyc"), root, expected) == p.IMPORT_WRONG_FILE


def test_the_preflight_and_the_gate_share_the_codes():
    from app.rag.evaluation import rag_preflight as pf
    assert (pf.IMPORT_UNRESOLVED, pf.IMPORT_OUTSIDE_REPO, pf.IMPORT_WRONG_FILE) == (
        p.IMPORT_UNRESOLVED, p.IMPORT_OUTSIDE_REPO, p.IMPORT_WRONG_FILE)


# ---- execution-time import verification: the real repository ---------------------------------------------------------
def test_every_runtime_module_resolves_to_its_own_file_in_this_process():
    assert p.check_loaded_imports(p.REPO_ROOT) == []


def test_loaded_runtime_modules_report_their_own_file():
    for name in r.C11_RUNTIME_MODULES:
        origin = p.loaded_module_origin(name)
        assert origin is not None and p.origin_problem(origin, p.REPO_ROOT, p._module_file(p.REPO_ROOT, name)) is None, name


# ---- execution-time import verification: isolated modules and temporary repositories ---------------------------------
@pytest.fixture()
def probe(tmp_path, monkeypatch):
    """``c11_probe`` (a package with one module) is the whole runtime; ``repo`` is the repository, ``site`` a stale copy."""
    monkeypatch.setattr(p, "C11_RUNTIME_MODULES", ("c11_probe", "c11_probe.mod"))
    monkeypatch.setattr(p, "C11_GATE_FILES", ())
    trees = {}
    for label in ("repo", "site", "other"):
        base = tmp_path / label
        (base / "c11_probe").mkdir(parents=True)
        (base / "c11_probe" / "__init__.py").write_text("")
        (base / "c11_probe" / "mod.py").write_text(f"VALUE = '{label}'\n")
        trees[label] = base
    yield trees
    for name in [n for n in sys.modules if n == "c11_probe" or n.startswith("c11_probe.")]:
        del sys.modules[name]
    importlib.invalidate_caches()


def load_from(monkeypatch, base):
    monkeypatch.syspath_prepend(str(base))
    importlib.invalidate_caches()
    importlib.import_module("c11_probe.mod")


def test_a_module_imported_from_the_repository_passes(probe, monkeypatch):
    load_from(monkeypatch, probe["repo"])
    assert p.check_loaded_imports(probe["repo"]) == []


def test_a_module_imported_from_a_stale_install_is_refused(probe, monkeypatch):
    load_from(monkeypatch, probe["site"])
    assert p.check_loaded_imports(probe["repo"]) == [(p.IMPORT_OUTSIDE_REPO, "c11_probe"),
                                                    (p.IMPORT_OUTSIDE_REPO, "c11_probe.mod")]


def test_a_shadow_that_won_after_the_repository_was_put_first_is_still_refused(probe, monkeypatch):
    monkeypatch.syspath_prepend(str(probe["repo"]))
    load_from(monkeypatch, probe["site"])  # a later path entry placed ahead of the repository wins the import
    assert {code for code, _ in p.check_loaded_imports(probe["repo"])} == {p.IMPORT_OUTSIDE_REPO}


def test_a_same_named_file_elsewhere_in_the_repository_is_the_wrong_file(probe, monkeypatch):
    shutil_copy = importlib.import_module("shutil").copytree
    shutil_copy(probe["other"] / "c11_probe", probe["repo"] / "elsewhere" / "c11_probe")
    load_from(monkeypatch, probe["repo"] / "elsewhere")
    assert {code for code, _ in p.check_loaded_imports(probe["repo"])} == {p.IMPORT_WRONG_FILE}


def test_a_module_that_claims_another_file_than_its_spec_is_unresolved(probe, monkeypatch):
    load_from(monkeypatch, probe["site"])
    sys.modules["c11_probe.mod"].__file__ = str(probe["repo"] / "c11_probe" / "mod.py")  # a lie about where it came from
    assert (p.IMPORT_UNRESOLVED, "c11_probe.mod") in p.check_loaded_imports(probe["repo"])


def test_a_module_that_is_not_loaded_is_judged_by_where_it_would_load_from_and_nothing_is_imported(probe, monkeypatch):
    monkeypatch.syspath_prepend(str(probe["repo"]))
    importlib.invalidate_caches()
    assert "c11_probe" not in sys.modules
    assert p.loaded_module_origin("c11_probe") == str(probe["repo"] / "c11_probe" / "__init__.py")
    assert "c11_probe" not in sys.modules and "c11_probe.mod" not in sys.modules
    # its submodule has no loaded parent: not examined through the import system at all, so it is unresolved
    assert p.loaded_module_origin("c11_probe.mod") is None
    assert "c11_probe" not in sys.modules


def test_a_module_that_cannot_be_found_is_missing(probe):
    assert (p.IMPORT_UNRESOLVED, "c11_probe") in p.check_loaded_imports(probe["repo"])


def test_a_missing_runtime_file_in_the_repository_is_reported(probe, monkeypatch):
    load_from(monkeypatch, probe["repo"])
    (probe["repo"] / "c11_probe" / "mod.py").unlink()
    assert p.check_loaded_imports(probe["repo"]) == [("RUNTIME_FILE_MISSING", "c11_probe.mod")]


def test_an_origin_function_that_raises_gives_a_finding_not_an_exception(probe):
    def boom(_name):
        raise RuntimeError("secret /private/path")
    problems = p.check_loaded_imports(probe["repo"], boom)
    assert problems == [(p.IMPORT_UNRESOLVED, "c11_probe"), (p.IMPORT_UNRESOLVED, "c11_probe.mod")]
    assert "secret" not in repr(problems)


def test_a_loaded_gate_module_must_come_from_the_repository_and_an_unloaded_one_is_not_imported(tmp_path, monkeypatch):
    root = copy_gate_files(tmp_path)
    monkeypatch.setattr(p, "C11_RUNTIME_MODULES", ())
    name = "app.rag.evaluation.rag_preflight"
    gate_paths = {relative.removesuffix(".py").replace("/", "."): str(root / relative) for relative in r.C11_GATE_FILES}
    wrong = str(tmp_path / "site" / "rag_preflight.py")
    for module in gate_paths:  # the three gate modules are loaded in this process (real or stand-in)
        monkeypatch.setitem(sys.modules, module, sys.modules.get(module) or SimpleNamespace(__file__="x", __spec__=None))
    assert p.check_loaded_imports(root, lambda module: gate_paths[module]) == []
    assert p.check_loaded_imports(root, lambda module: wrong if module == name else gate_paths[module]) == [
        (p.IMPORT_OUTSIDE_REPO, name)]
    monkeypatch.delitem(sys.modules, name)
    asked = []
    assert p.check_loaded_imports(root, lambda module: asked.append(module) or gate_paths[module]) == []
    assert name not in asked and name not in sys.modules  # an unloaded gate module is neither judged nor imported


# ---- the gate: import verification and gate files, fail closed -------------------------------------------------------
class Origins:
    def __init__(self, table=None):
        self.table = table or {}
        self.calls = 0

    def __call__(self, name):
        self.calls += 1
        return self.table.get(name, p.loaded_module_origin(name))


def test_the_gate_refuses_a_shadowed_import_with_sanitized_findings(tmp_path):
    victim = r.C11_RUNTIME_MODULES[0]
    shadow = str(tmp_path / "site" / "shadow_SECRET.py")
    gate = p.PreflightIdentityGate(IDENT, GATE, collect=lambda root: IDENT, origin_of=Origins({victim: shadow}))
    with pytest.raises(p.RunPrepError) as exc:
        gate.verify()
    assert exc.value.code == "IMPORTS_NOT_VERIFIED" and gate.findings == ((p.IMPORT_OUTSIDE_REPO, victim),)
    shown = repr(exc.value) + str(exc.value) + repr(gate.findings)
    assert "SECRET" not in shown and str(tmp_path) not in shown
    with pytest.raises(p.RunPrepError) as again:  # permanent for this gate
        gate.verify()
    assert again.value.code == "IMPORTS_NOT_VERIFIED"


def test_the_gate_refuses_a_missing_or_wrong_file_import(tmp_path):
    gone, wrong = r.C11_RUNTIME_MODULES[0], r.C11_RUNTIME_MODULES[1]
    inside = str(p.REPO_ROOT / "app/rag/evaluation/rag_report.py")
    origins = Origins({gone: None, wrong: inside})
    gate = p.PreflightIdentityGate(IDENT, GATE, collect=lambda root: IDENT, origin_of=origins)
    with pytest.raises(p.RunPrepError):
        gate.verify()
    codes = dict((module, code) for code, module in gate.findings)
    assert codes[gone] == p.IMPORT_UNRESOLVED and codes[wrong] == p.IMPORT_WRONG_FILE


def test_the_expensive_checks_are_cached_but_the_imports_are_rechecked_on_every_call():
    origins = Origins()
    collector = CountingCollector(IDENT)
    gate_calls = []
    gate = p.PreflightIdentityGate(IDENT, GATE, collect=collector, collect_gate=lambda root: gate_calls.append(1) or GATE,
                                   origin_of=origins)
    gate.verify()
    first = origins.calls
    assert first > 0
    gate.verify()
    gate.verify()
    assert collector.calls == 1 and len(gate_calls) == 1  # identity and gate-file hashing: once
    assert origins.calls == 3 * first and gate.findings == ()  # import origins: every call


def test_a_failure_is_permanent_and_nothing_is_checked_again(tmp_path):
    victim = r.C11_RUNTIME_MODULES[0]
    origins = Origins({victim: str(tmp_path / "site" / "shadow.py")})
    collector = CountingCollector(IDENT)
    gate = p.PreflightIdentityGate(IDENT, GATE, collect=collector, origin_of=origins)
    with pytest.raises(p.RunPrepError) as first:
        gate.verify()
    seen = origins.calls
    origins.table.clear()  # the module now looks right
    for _ in range(3):
        with pytest.raises(p.RunPrepError) as again:
            gate.verify()
        assert again.value.code == first.value.code == "IMPORTS_NOT_VERIFIED"
    assert origins.calls == seen and collector.calls == 1
    assert gate.findings == ((p.IMPORT_OUTSIDE_REPO, victim),)


def test_a_failed_static_check_is_permanent_and_the_imports_are_never_examined():
    origins = Origins()
    gate = p.PreflightIdentityGate(IDENT, GATE, collect=lambda root: IDENT, collect_gate=lambda root: "0" * 64,
                                   origin_of=origins)
    for _ in range(3):
        with pytest.raises(p.RunPrepError) as exc:
            gate.verify()
        assert exc.value.code == "GATE_FILES_CHANGED"
    assert origins.calls == 0


def test_a_shadow_after_a_successful_verification_is_caught_with_real_modules(probe, monkeypatch):
    load_from(monkeypatch, probe["repo"])
    gate = p.PreflightIdentityGate(IDENT, GATE, root=probe["repo"], collect=lambda root: IDENT,
                                   collect_gate=lambda root: GATE)
    gate.verify()
    gate.verify()  # still fine: nothing changed
    for name in ("c11_probe.mod", "c11_probe"):
        del sys.modules[name]
    load_from(monkeypatch, probe["site"])  # reloaded from a stale install
    with pytest.raises(p.RunPrepError) as exc:
        gate.verify()
    assert exc.value.code == "IMPORTS_NOT_VERIFIED"
    assert gate.findings == ((p.IMPORT_OUTSIDE_REPO, "c11_probe"), (p.IMPORT_OUTSIDE_REPO, "c11_probe.mod"))


def test_a_module_loaded_since_the_previous_call_is_included_and_nothing_is_imported_to_inspect_it(probe, monkeypatch):
    monkeypatch.syspath_prepend(str(probe["repo"]))
    importlib.invalidate_caches()
    importlib.import_module("c11_probe")  # only the package is loaded; the module below is not
    gate = p.PreflightIdentityGate(IDENT, GATE, root=probe["repo"], collect=lambda root: IDENT,
                                   collect_gate=lambda root: GATE)
    gate.verify()
    assert "c11_probe.mod" not in sys.modules  # inspecting an unloaded module did not import it
    spec = importlib.util.spec_from_file_location("c11_probe.mod", probe["site"] / "c11_probe" / "mod.py")
    shadow = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(shadow)
    sys.modules["c11_probe.mod"] = shadow  # something loads it from the wrong place between two provider calls
    with pytest.raises(p.RunPrepError) as exc:
        gate.verify()
    assert exc.value.code == "IMPORTS_NOT_VERIFIED" and gate.findings == ((p.IMPORT_OUTSIDE_REPO, "c11_probe.mod"),)


def test_a_module_removed_after_a_successful_verification_is_still_resolved_not_imported(probe, monkeypatch):
    load_from(monkeypatch, probe["repo"])
    gate = p.PreflightIdentityGate(IDENT, GATE, root=probe["repo"], collect=lambda root: IDENT,
                                   collect_gate=lambda root: GATE)
    gate.verify()
    del sys.modules["c11_probe.mod"]
    gate.verify()  # its parent is loaded and it would still load from the repository
    assert "c11_probe.mod" not in sys.modules


def test_a_changed_gate_file_refuses_execution(tmp_path):
    root = copy_gate_files(tmp_path)
    recorded = p.collect_gate_files_sha256(root)
    (root / r.C11_GATE_FILES[1]).write_bytes(b"# tampered after the preflight\n")
    gate = p.PreflightIdentityGate(IDENT, recorded, collect=lambda r_: IDENT, collect_gate=p.collect_gate_files_sha256,
                                   origin_of=Origins())
    gate._root = root
    with pytest.raises(p.RunPrepError) as exc:
        gate.verify()
    assert exc.value.code == "GATE_FILES_CHANGED"


def test_an_unreadable_gate_file_or_a_failing_import_check_is_unverifiable_without_detail(monkeypatch):
    def boom(_root):
        raise OSError("secret /private/gate/file")
    gate = p.PreflightIdentityGate(IDENT, GATE, collect=lambda root: IDENT, collect_gate=boom)
    with pytest.raises(p.RunPrepError) as exc:
        gate.verify()
    assert exc.value.code == "GATE_FILES_UNVERIFIABLE" and "secret" not in repr(exc.value) + str(exc.value.__cause__)
    monkeypatch.setattr(p, "check_loaded_imports", lambda *a, **k: (_ for _ in ()).throw(RuntimeError("secret")))
    gate = p.PreflightIdentityGate(IDENT, GATE, collect=lambda root: IDENT)
    with pytest.raises(p.RunPrepError) as second:
        gate.verify()
    assert second.value.code == "IMPORTS_UNVERIFIABLE" and "secret" not in repr(second.value)


def test_the_gate_checks_identity_first_then_gate_files_then_imports():
    order = []
    gate = p.PreflightIdentityGate(
        IDENT, GATE, collect=lambda root: order.append("identity") or IDENT,
        collect_gate=lambda root: order.append("gate") or GATE, origin_of=lambda name: order.append("imports") or None)
    with pytest.raises(p.RunPrepError):
        gate.verify()
    assert order[:2] == ["identity", "gate"] and set(order[2:]) == {"imports"}


def test_the_gate_and_the_factory_need_a_well_formed_gate_digest():
    for bad in (None, "", "short", 5):
        with pytest.raises(p.RunPrepError) as exc:
            p.PreflightIdentityGate(IDENT, bad)
        assert exc.value.code == "PREFLIGHT_GATE_DIGEST_REQUIRED"
    with pytest.raises(TypeError):
        p.build_run_driver(preflight_identity=IDENT)  # keyword-only and required
    with pytest.raises(p.RunPrepError):
        p.build_run_driver(preflight_identity=IDENT, preflight_gate_files_sha256="x")


def test_the_factory_gate_carries_the_digest_and_the_real_checks(tmp_path):
    driver = p.build_run_driver(preflight_identity=IDENT, preflight_gate_files_sha256=GATE, **driver_arguments(tmp_path))
    try:
        driver._execution_gate.verify()  # the real repository, the real modules, the real files
    finally:
        driver.close()
