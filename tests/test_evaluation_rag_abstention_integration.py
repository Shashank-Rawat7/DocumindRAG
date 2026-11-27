"""C11: classifier integration with the run driver and the runtime code identity (offline, no DB, no provider).

Run focused: pytest tests/test_evaluation_rag_abstention_integration.py --noconftest

The driver itself needs a database to run, so the driver-side checks here read its source (AST). The DB-backed
behaviour is covered in tests/test_evaluation_rag_driver.py (run on a machine with the test database).
The Hindi and Romanized Hindi patterns are AI drafts; the classifier is not frozen.
"""
import ast
import inspect
from pathlib import Path

import pytest

from app.rag.evaluation import rag_abstention as a
from app.rag.evaluation import rag_report as r
from app.rag.evaluation.report import hash_source_bytes
from app.rag.evaluation.schema import EvaluationDataError
from tests import test_evaluation_rag_report as t

ROOT = Path(__file__).resolve().parents[1]
DRIVER = ROOT / "app/rag/evaluation/rag_driver.py"
ROOTS = ("app.rag.evaluation.rag_driver", "app.rag.evaluation.rag_baseline", "app.rag.evaluation.rag_abstention",
         "app.rag.evaluation.rag_run_prep")


def source_path(module):
    base = ROOT / module.replace(".", "/")
    for candidate in (base.with_suffix(".py"), base / "__init__.py"):
        if candidate.exists():
            return candidate
    return None


def import_closure(roots):
    seen, stack = {}, list(roots)
    while stack:
        name = stack.pop()
        path = None if name in seen else source_path(name)
        if path is None:
            continue
        seen[name] = path
        for node in ast.walk(ast.parse(path.read_text(encoding="utf-8"))):
            if isinstance(node, ast.ImportFrom) and node.module and node.level == 0:
                stack += [node.module] + [f"{node.module}.{alias.name}" for alias in node.names]
            elif isinstance(node, ast.Import):
                stack += [alias.name for alias in node.names]
    return {m for m in seen if m.startswith("app.")}


def driver_tree():
    return ast.parse(DRIVER.read_text(encoding="utf-8"))


# ---- the driver hands the classifier the published text and the persisted citation count --------------------
def test_annotator_alias_is_text_and_citation_count():
    (alias,) = [n for n in driver_tree().body if isinstance(n, ast.Assign)
                and any(isinstance(x, ast.Name) and x.id == "Annotator" for x in n.targets)]
    args, result = alias.value.slice.elts  # Callable[[str, int], AbstentionAnnotation]
    assert [x.id for x in args.elts] == ["str", "int"] and result.id == "AbstentionAnnotation"


def test_driver_calls_the_hook_once_with_published_text_and_len_of_citations():
    calls = [n for n in ast.walk(driver_tree()) if isinstance(n, ast.Call) and isinstance(n.func, ast.Attribute)
             and n.func.attr == "_annotate"]
    (call,) = calls
    published, count = call.args
    assert not call.keywords and len(call.args) == 2
    assert isinstance(published, ast.Name) and published.id == "published_text"
    assert isinstance(count, ast.Call) and count.func.id == "len"
    assert len(count.args) == 1 and count.args[0].id == "citations"
    # nothing about the question, the section or the gold label can reach the hook
    names = {n.id for arg in call.args for n in ast.walk(arg) if isinstance(n, ast.Name)}
    attrs = {n.attr for arg in call.args for n in ast.walk(arg) if isinstance(n, ast.Attribute)}
    assert names == {"published_text", "len", "citations"} and not attrs


def test_citation_count_is_the_number_of_persisted_message_citation_rows():
    text = DRIVER.read_text(encoding="utf-8")
    # rows of the assistant message, read back from the database after the run ...
    assert "select(MessageCitation).where(\n                    MessageCitation.message_id == request.assistant_message_id)" in text
    assert "db_citations = [_citation_values(c) for c in (citations or [])]" in text
    # ... become the record's citations, and the hook gets exactly their number
    assert "citations = tuple(CitationRecord(**values) for values in db_citations)" in text
    assert text.index("citations = tuple(CitationRecord(") < text.index("self._annotate(published_text, len(citations))")


def test_real_annotator_has_the_hook_signature():
    assert list(inspect.signature(a.annotate).parameters) == ["text", "citation_count"]


def test_classifier_output_feeds_the_record_for_the_counted_citations():
    for n in (0, 1, 2):
        citations = tuple(t.citation(ordinal=i + 1, marker=i + 1, chunk_id=101 + i, chunk_index=i + 1)
                          for i in range(n))
        ann = a.annotate("The provided documents do not contain this information.", len(citations))
        expected = r.AbstentionClass.ABSTAIN if n == 0 else r.AbstentionClass.MIXED
        assert ann.abstention_class is expected
        section = r.Section.UNANSWERABLE if n == 0 else r.Section.ANSWERABLE
        t.answered("q01", section, citations=citations, abstention_class=ann.abstention_class,
                   weak_match_only=ann.weak_match_only, abstention_pattern_ids=ann.pattern_ids,
                   answer_script_profile=ann.script_profile)


def test_a_wrong_count_is_not_silently_accepted_by_the_record_schema():
    # one persisted citation but the hook was (wrongly) told 0 -> ABSTAIN with a citation: the schema refuses it
    ann = a.annotate("The provided documents do not contain this information.", 0)
    with pytest.raises(EvaluationDataError):
        t.answered("q01", citations=(t.citation(),), abstention_class=ann.abstention_class,
                   weak_match_only=ann.weak_match_only, abstention_pattern_ids=ann.pattern_ids)


# ---- runtime code identity ------------------------------------------------------------------------------------
def test_runtime_lists_are_unique_and_cover_the_classifier():
    modules = r.C11_RUNTIME_MODULES
    assert len(set(modules)) == len(modules) and list(modules) == sorted(modules)
    assert {"app.rag.evaluation.rag_abstention", "app.rag.evaluation.rag_driver", "app.rag.evaluation.rag_report"} <= set(modules)
    assert r.C11_RUNTIME_ARTIFACTS == ("app/rag/evaluation/rag_abstention_patterns.json",)
    for module in modules:
        assert source_path(module) is not None, module
    assert (ROOT / r.C11_RUNTIME_ARTIFACTS[0]).is_file()
    assert a.PATTERN_TABLE_PATH == ROOT / r.C11_RUNTIME_ARTIFACTS[0]


def test_module_list_equals_the_import_closure_of_driver_baseline_and_classifier():
    assert set(r.C11_RUNTIME_MODULES) == import_closure(ROOTS)


def runtime_hashes(overrides=None):
    overrides = overrides or {}
    out = []
    for name in r.C11_RUNTIME_MODULES:
        path = source_path(name)
        data = overrides.get(name, path.read_bytes())
        out.append(r.ModuleHash(name, hash_source_bytes(data)))
    for rel in r.C11_RUNTIME_ARTIFACTS:
        out.append(r.ModuleHash(rel, hash_source_bytes(overrides.get(rel, (ROOT / rel).read_bytes()))))
    return tuple(out)


def test_identity_changes_when_the_classifier_or_the_pattern_table_changes():
    base = r.combine_module_hashes(runtime_hashes())
    code = (ROOT / "app/rag/evaluation/rag_abstention.py").read_bytes()
    table = (ROOT / r.C11_RUNTIME_ARTIFACTS[0]).read_bytes()
    assert r.combine_module_hashes(runtime_hashes({"app.rag.evaluation.rag_abstention": code + b"#"})) != base
    assert r.combine_module_hashes(runtime_hashes({r.C11_RUNTIME_ARTIFACTS[0]: table + b" "})) != base
    # line endings are normalised, as in the E2 identity method
    assert r.combine_module_hashes(runtime_hashes({r.C11_RUNTIME_ARTIFACTS[0]: table.replace(b"\n", b"\r\n")})) == base


def test_run_identity_accepts_the_runtime_hashes_and_records_the_classifier_metadata():
    hashes = runtime_hashes()
    identity = t.identity(
        runtime_module_hashes=hashes, code_identity_sha256=r.combine_module_hashes(hashes),
        classifier_version=a.CLASSIFIER_VERSION, pattern_table_sha256=a.pattern_table_sha256(),
        normalization_version=a.NORMALIZATION_VERSION)
    assert identity.classifier_metadata_complete
    assert {h.module for h in identity.runtime_module_hashes} >= {
        "app.rag.evaluation.rag_abstention", "app/rag/evaluation/rag_abstention_patterns.json"}


def test_integration_ships_the_approved_table_and_never_changes_the_status_itself():
    # The status is a value in the owner-approved table; nothing in the module or the integration sets or edits it.
    assert a.review_status() == "reviewed_approved"
    assert not hasattr(a, "set_review_status") and not hasattr(a, "approve")
