"""Offline tests of the C11 runner entrypoint. Every collaborator is a fake; no database, provider or embedder is used."""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

import pytest

from app.rag.evaluation import rag_preflight as pf
from app.rag.evaluation import rag_run_prep as prep
from app.rag.evaluation import rag_runner as rr


class Boom(Exception):
    pass


def args(**over):
    base = dict(repo_root=Path("/repo"), expectations_path="/x/e.json", expectations_sha256="a" * 64,
                corpus_state="v4", dev_path=Path("/d/dev.jsonl"), corpus_dir=Path("/c"), evidence_dir=Path("/ev"),
                backup_path=Path("/b"), owner_id=3, run_id="run-1")
    base.update(over)
    return rr.RunnerArgs(**base)


class Log:
    def __init__(self):
        self.calls = []

    def __call__(self, name):
        self.calls.append(name)


def make_deps(log=None, *, report=None, run_result=None, fail=None, signature="emb"):
    log = log if log is not None else Log()
    fail = fail or {}

    def step(name, value=None):
        def call(*a, **k):
            log(name)
            if name in fail:
                raise fail[name]
            return value
        return call

    report = report if report is not None else pf.PreflightReport(
        (), (), {"gate_files_sha256": "g" * 64}, runtime_identity=object())
    driver = SimpleNamespace(closed=False)
    driver.run = lambda questions: (log("run"), run_result or SimpleNamespace(stop_reason="completed"))[1]
    driver.close = lambda: (log("driver_close"), setattr(driver, "closed", True))
    built = {}

    def build_driver(**kw):
        log("build_driver")
        if "build_driver" in fail:
            raise fail["build_driver"]
        built.update(kw)
        return driver

    provider = SimpleNamespace(close=lambda: log("provider_close"))

    def make_provider(_settings):
        log("provider")
        if "provider" in fail:
            raise fail["provider"]
        return provider

    captured = {}

    def preflight(inp):
        log("preflight")
        if "preflight" in fail:
            raise fail["preflight"]
        captured.update(inputs=inp)
        return report

    scratch = rr.ScratchAccess("postgresql://x", lambda sql: [], lambda: None, lambda inputs: {1: "k"},
                               close=lambda: log("scratch_close"))
    inputs = SimpleNamespace(questions=("q",))
    deps = rr.RunnerDeps(
        load_settings=step("settings", SimpleNamespace(model="m", daily_token_limit=10_000_000)),
        load_expectations=step("expectations", object()), load_inputs=step("inputs", inputs),
        open_scratch=lambda *a: (log("scratch"), fail.get("scratch") and (_ for _ in ()).throw(fail["scratch"]), scratch)[2], make_embedder=step("embedder", object()),
        embedder_signature=lambda e: signature, make_git=step("git", object()), make_provider=make_provider,
        preflight=preflight,
        build_driver=build_driver, to_questions=step("questions", ("q1",)), chunker_version=lambda: "c2.1-v4")
    return deps, log, built, driver, captured


def test_orchestration_order_and_wiring():
    deps, log, built, driver, captured = make_deps()
    out = rr.run_c11(args(), deps)
    assert out.exit_code == rr.EXIT_COMPLETED and out.code == "completed"
    assert log.calls == ["settings", "expectations", "inputs", "questions", "scratch", "embedder", "git", "preflight", "provider",
                         "build_driver", "run", "driver_close", "provider_close", "scratch_close"]
    assert built["preflight_gate_files_sha256"] == "g" * 64 and built["run_id"] == "run-1" and built["owner_id"] == 3
    assert built["corpus_keys"] == {1: "k"}
    assert captured["inputs"].model == "m" and captured["inputs"].embedder_signature == "emb"
    assert "annotate" not in built and "execution_gate" not in built and "pacing_seconds" not in built
    assert "min_call_interval_seconds" not in built


def test_preflight_failure_builds_no_provider_and_no_driver():
    report = pf.PreflightReport((pf.Finding("IDENTITY_X", "loc"),), (), {})
    deps, log, *_ = make_deps(report=report)
    out = rr.run_c11(args(), deps)
    assert out.exit_code == rr.EXIT_REFUSED and out.code == "PREFLIGHT_REFUSED" and ("IDENTITY_X", "loc") in out.findings
    assert "provider" not in log.calls and "build_driver" not in log.calls and "run" not in log.calls
    assert log.calls[-1] == "scratch_close"


def test_deferred_preflight_is_a_refusal():
    report = pf.PreflightReport((), ("embedder",), {"gate_files_sha256": "g" * 64}, runtime_identity=object())
    deps, log, *_ = make_deps(report=report, signature=None)
    out = rr.run_c11(args(), deps)
    assert out.code == "PREFLIGHT_REFUSED" and ("DEFERRED", "embedder") in out.findings and "provider" not in log.calls


def test_a_pass_without_identity_or_gate_digest_is_refused():
    for report in (pf.PreflightReport((), (), {"gate_files_sha256": "g" * 64}),
                   pf.PreflightReport((), (), {}, runtime_identity=object())):
        deps, log, *_ = make_deps(report=report)
        assert rr.run_c11(args(), deps).code == "PREFLIGHT_REFUSED" and "build_driver" not in log.calls


@pytest.mark.parametrize("step,code", [("expectations", "EXPECTATIONS_REFUSED"), ("inputs", "INPUTS_REFUSED"),
                                       ("questions", "INPUTS_REFUSED"), ("settings", "SETTINGS_REFUSED")])
def test_invalid_expectations_inputs_or_settings_stop_everything(step, code):
    deps, log, *_ = make_deps(fail={step: Boom("secret-value /private/path")})
    out = rr.run_c11(args(), deps)
    assert out.exit_code == rr.EXIT_REFUSED and out.code == code
    assert "secret-value" not in repr(out) and "scratch" not in log.calls and "preflight" not in log.calls
    assert "provider" not in log.calls and "build_driver" not in log.calls


def test_expectations_error_code_is_kept_but_nothing_else():
    deps, *_ = make_deps(fail={"expectations": pf.PreflightError("EXPECTATIONS_HASH_MISMATCH")})
    out = rr.run_c11(args(), deps)
    assert out.findings == (("DETAIL", "EXPECTATIONS_HASH_MISMATCH"),)


def test_scratch_or_embedder_failure_refuses_before_preflight():
    for step in ("scratch", "embedder"):
        deps, log, *_ = make_deps(fail={step: Boom("postgresql://u:pw@h/db")})
        out = rr.run_c11(args(), deps)
        assert out.code == "SCRATCH_REFUSED" and "pw" not in repr(out) and "preflight" not in log.calls


@pytest.mark.parametrize("state,code", [(None, "CORPUS_STATE_UNRESOLVED"), ("v5", "CORPUS_STATE_UNRESOLVED"),
                                        ("v3", "CORPUS_STATE_MISMATCH")])
def test_corpus_state_is_explicit_and_must_match_the_code(state, code):
    deps, log, *_ = make_deps()
    out = rr.run_c11(args(corpus_state=state), deps)
    assert out.code == code and out.exit_code == rr.EXIT_REFUSED and log.calls == []


def test_v3_is_accepted_only_with_a_v3_chunker():
    deps, log, *_ = make_deps()
    deps = rr.RunnerDeps(**{**{f: getattr(deps, f) for f in rr.RunnerDeps.__dataclass_fields__},
                            "chunker_version": lambda: "c2.1-v3"})
    assert rr.run_c11(args(corpus_state="v3"), deps).exit_code == rr.EXIT_COMPLETED


@pytest.mark.parametrize("over,code", [(dict(run_id="../x"), "RUN_ID_INVALID"), (dict(run_id=""), "RUN_ID_INVALID"),
                                       (dict(owner_id=0), "OWNER_INVALID"), (dict(owner_id=True), "OWNER_INVALID")])
def test_run_id_and_owner_are_validated(over, code):
    deps, log, *_ = make_deps()
    assert rr.run_c11(args(**over), deps).code == code and log.calls == []


def test_early_stop_is_reported_and_resources_are_closed():
    deps, log, *_ = make_deps(run_result=SimpleNamespace(stop_reason="identity_unverified"))
    out = rr.run_c11(args(), deps)
    assert out.exit_code == rr.EXIT_EARLY_STOP and out.code == "identity_unverified"
    assert log.calls[-3:] == ["driver_close", "provider_close", "scratch_close"]


def test_driver_construction_failure_closes_the_scratch_access():
    deps, log, *_ = make_deps(fail={"provider": Boom("sk-secret")})
    out = rr.run_c11(args(), deps)
    assert out.code == "PROVIDER_OR_CORPUS_REFUSED" and "sk-secret" not in repr(out) and "scratch_close" in log.calls
    assert "build_driver" not in log.calls


def test_the_default_wiring_uses_the_existing_implementations_and_keeps_the_controls_fixed():
    # build_run_driver itself refuses a changed control or annotator; the runner passes neither.
    with pytest.raises(prep.RunPrepError):
        prep.build_run_driver(preflight_identity=object(), preflight_gate_files_sha256="g" * 64, pacing_seconds=0)
    with pytest.raises(prep.RunPrepError):
        prep.build_run_driver(preflight_identity=object(), preflight_gate_files_sha256="g" * 64, annotate=lambda *a: None)


def test_importing_the_runner_loads_no_provider_database_or_embedder_module():
    import subprocess
    import sys
    code = ("import sys; import app.rag.evaluation.rag_runner; "
            "bad=[m for m in ('groq','sqlalchemy','torch','transformers','app.rag.embedder','app.rag.chat_provider_groq') "
            "if m in sys.modules]; print(bad)")
    env = {"DATABASE_URL": "postgresql://u:p@localhost/x", "SECRET_KEY": "k" * 40, "CHAT_DAILY_TOKEN_LIMIT": "10000000",
           "PYTHONDONTWRITEBYTECODE": "1", "PATH": __import__("os").environ.get("PATH", "")}
    done = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, env=env,
                          cwd=str(Path(__file__).resolve().parents[1]), check=False)
    assert done.returncode == 0, done.stderr[-300:]
    assert done.stdout.strip() == "[]"


# ----------------------------------------------------------------------------------------- cleanup and sanitized errors
def test_a_provider_built_before_a_driver_failure_is_closed():
    deps, log, *_ = make_deps(fail={"build_driver": prep.RunPrepError("CONTROLS_FIXED", "secret-detail")})
    out = rr.run_c11(args(), deps)
    assert out.exit_code == rr.EXIT_REFUSED and out.code == "DRIVER_REFUSED" and out.findings == (("DETAIL", "CONTROLS_FIXED"),)
    assert "secret-detail" not in repr(out) and "run" not in log.calls
    assert log.calls[-2:] == ["provider_close", "scratch_close"]


def test_an_unexpected_driver_construction_error_reports_only_its_class_name():
    deps, log, *_ = make_deps(fail={"build_driver": Boom("sk-secret postgresql://u:pw@h/db")})
    out = rr.run_c11(args(), deps)
    assert out.code == "DRIVER_REFUSED" and out.findings == (("DETAIL", "Boom"),) and "sk-secret" not in repr(out)
    assert "provider_close" in log.calls and "scratch_close" in log.calls


def test_an_unexpected_preflight_error_is_sanitized_and_builds_nothing():
    deps, log, *_ = make_deps(fail={"preflight": Boom("/private/key sk-secret")})
    out = rr.run_c11(args(), deps)
    assert out.exit_code == rr.EXIT_REFUSED and out.code == "PREFLIGHT_ERROR" and out.findings == (("DETAIL", "Boom"),)
    assert "sk-secret" not in repr(out) and "provider" not in log.calls and "build_driver" not in log.calls
    assert log.calls[-1] == "scratch_close"


def test_an_execution_error_is_its_own_exit_code_sanitized_and_closes_everything():
    deps, log, built, driver, _ = make_deps()
    driver.run = lambda questions: (_ for _ in ()).throw(Boom("sk-secret"))
    out = rr.run_c11(args(), deps)
    assert out.exit_code == rr.EXIT_ERROR and out.code == "RUN_ERROR" and out.findings == (("DETAIL", "Boom"),)
    assert "sk-secret" not in repr(out) and driver.closed
    assert log.calls[-3:] == ["driver_close", "provider_close", "scratch_close"]


def test_a_failing_closer_does_not_hide_the_result_or_stop_the_other_closers():
    deps, log, built, driver, _ = make_deps()
    driver.close = lambda: (_ for _ in ()).throw(Boom("x"))
    out = rr.run_c11(args(), deps)
    assert out.code == "completed" and log.calls[-2:] == ["provider_close", "scratch_close"]


def test_the_error_detail_never_echoes_a_message_or_a_free_form_code():
    class WithCode(Exception):
        code = "has spaces and a secret"

    assert rr._error_detail(WithCode("m")) == "WithCode" and rr._error_detail(Boom("m")) == "Boom"
    assert rr._error_detail(prep.RunPrepError("GATE_FIXED", "d")) == "GATE_FIXED"


# ------------------------------------------------------------------------------------------------- embedder signature
class FakeEmbedder:
    FIELDS = {"embedder_version": "e1", "model_id": "m", "model_revision": "r", "torch_version": "t", "device": "cpu"}

    def signature_fields(self):
        return dict(self.FIELDS)


def test_the_embedder_signature_is_exactly_the_embedder_component_of_the_indexed_signature():
    import json

    from app.rag import chunking, indexing

    embedder = FakeEmbedder()
    indexed = indexing.build_signature(chunking.ChunkerConfig(), embedder)
    own = rr.canonical_embedder_signature(embedder)
    component = json.dumps(json.loads(indexed)["embedder"], sort_keys=True, separators=(",", ":"), ensure_ascii=True)
    assert own == component and own != indexed and own in indexed


def test_the_embedder_signature_is_deterministic_and_changes_with_any_field():
    a = rr.canonical_embedder_signature(FakeEmbedder())
    assert a == rr.canonical_embedder_signature(FakeEmbedder())
    other = FakeEmbedder()
    other.signature_fields = lambda: {**FakeEmbedder.FIELDS, "torch_version": "t2"}
    assert rr.canonical_embedder_signature(other) != a


def test_the_runner_is_a_gate_file_and_not_runtime_code():
    from app.rag.evaluation import rag_report as report

    assert "app/rag/evaluation/rag_runner.py" in report.C11_GATE_FILES
    assert "app.rag.evaluation.rag_runner" not in report.C11_RUNTIME_MODULES


# ------------------------------------------------------------------------------------------- the real scratch access
def test_the_real_scratch_access_reads_the_settings_database_url_and_never_connects(monkeypatch):
    """``real_deps().open_scratch`` must read the settings field ``database_url`` (an uppercase attribute does not exist).
    ``create_engine`` is replaced, so no connection is made and no database is needed."""
    import sqlalchemy

    from app.core import config

    url = "postgresql://u:p@localhost:5434/documind_scratch_test"
    seen = []

    class FakeEngine:
        disposed = False

        def dispose(self):
            FakeEngine.disposed = True

    import sys

    import app.rag
    import app.rag.evaluation

    # The corpus and pool modules are only used by ``corpus_keys`` (never called here) and pull in the web framework:
    # stand-ins keep this test independent of them.
    for package, name in ((app.rag, "corpus_ingest"), (app.rag.evaluation, "pool"), (app.rag.evaluation, "pool_db")):
        stand_in = SimpleNamespace()
        monkeypatch.setitem(sys.modules, f"{package.__name__}.{name}", stand_in)
        monkeypatch.setattr(package, name, stand_in, raising=False)
    monkeypatch.setattr(config.settings, "database_url", url)
    monkeypatch.setattr(sqlalchemy, "create_engine", lambda target, *a, **k: (seen.append(target), FakeEngine())[1])
    access = rr.real_deps().open_scratch(args(), SimpleNamespace(), SimpleNamespace())
    assert seen == [url] and access.database_url == url
    assert callable(access.run_query) and callable(access.session_factory) and callable(access.corpus_keys)
    access.close()
    assert FakeEngine.disposed


def test_running_the_module_is_a_real_entrypoint_and_refuses_without_arguments():
    """Without a ``__main__`` guard ``python -m`` would import the module and exit 0 having run nothing. With no
    arguments argparse refuses (exit 2) before any database, provider or embedder is created."""
    import os
    import subprocess
    import sys

    env = {"DATABASE_URL": "postgresql://u:p@localhost/x", "SECRET_KEY": "k" * 40, "CHAT_DAILY_TOKEN_LIMIT": "10000000",
           "PYTHONDONTWRITEBYTECODE": "1", "PATH": os.environ.get("PATH", "")}
    done = subprocess.run([sys.executable, "-m", "app.rag.evaluation.rag_runner"], capture_output=True, text=True, env=env,
                          cwd=str(Path(__file__).resolve().parents[1]), check=False)
    assert done.returncode == 2 and "--repo-root" in done.stderr, (done.returncode, done.stderr[-300:])


def test_corpus_mapping_gets_the_embedding_id_and_never_the_composite_signature(monkeypatch):
    """``pool.map_documents`` compares ``documents.indexed_embedding_id`` (``<model id>@<revision>``) with its
    ``embedding_id``. ``corpus_keys`` must pass exactly that value and never ``facts.signature``, the composite
    ``indexed_signature``. Every collaborator is a fake: no database, provider or embedder is used."""
    import sys
    from contextlib import contextmanager

    import sqlalchemy

    import app.rag
    import app.rag.evaluation
    from app.core import config

    composite = "COMPOSITE-INDEXED-SIGNATURE"
    seen = {}

    @contextmanager
    def read_only_session(engine, *, upload_root):
        yield SimpleNamespace(document_rows=lambda files: ["row"])

    def map_documents(manifest, documents, **kw):
        seen.update(kw, manifest=manifest, documents=documents)
        return SimpleNamespace(key_by_id={7: "k1"})

    fakes = {
        "corpus_ingest": SimpleNamespace(load_corpus=lambda manifest_path, corpus_dir: SimpleNamespace(
            files=(SimpleNamespace(corpus_key="k1", filename="f1.txt"),))),
        "pool": SimpleNamespace(map_documents=map_documents),
        "pool_db": SimpleNamespace(read_only_session=read_only_session, documents_from_rows=lambda rows: SimpleNamespace(
            documents=("doc",), signature=composite)),
    }
    for package, name in ((app.rag, "corpus_ingest"), (app.rag.evaluation, "pool"), (app.rag.evaluation, "pool_db")):
        monkeypatch.setitem(sys.modules, f"{package.__name__}.{name}", fakes[name])
        monkeypatch.setattr(package, name, fakes[name], raising=False)
    monkeypatch.setattr(config.settings, "database_url", "postgresql://u:p@localhost:5434/scratch_test")
    monkeypatch.setattr(config.settings, "embedding_model_id", "some/model-id")
    monkeypatch.setattr(config.settings, "embedding_model_revision", "rev123")
    monkeypatch.setattr(sqlalchemy, "create_engine", lambda target, *a, **k: SimpleNamespace(dispose=lambda: None))

    access = rr.real_deps().open_scratch(args(owner_id=10), SimpleNamespace(), SimpleNamespace())
    keys = access.corpus_keys(SimpleNamespace(manifest="the-manifest"))

    assert seen["embedding_id"] == "some/model-id@rev123"
    assert seen["embedding_id"] != composite and composite not in seen["embedding_id"]
    assert seen["owner_id"] == 10 and seen["manifest"] == "the-manifest" and seen["documents"] == ("doc",)
    assert seen["expected_filenames"] == {"k1": "f1.txt"}
    assert keys == {7: "k1"}


_MAPPER_SCRIPT = """
import sys
import types
try:
    import fastapi  # noqa: F401
except ModuleNotFoundError:  # only the web framework is stood in for; every model import stays real
    class _Stub(types.ModuleType):
        def __getattr__(self, name):
            if name.startswith("__"):
                raise AttributeError(name)
            return object
    for _name in ("fastapi", "fastapi.responses", "fastapi.security", "fastapi.middleware", "fastapi.middleware.cors",
                  "fastapi.staticfiles", "starlette", "starlette.datastructures"):
        sys.modules[_name] = _Stub(_name)
import sqlalchemy
sqlalchemy.create_engine = lambda url, *a, **k: types.SimpleNamespace(dispose=lambda: None)
from pathlib import Path
from app.rag.evaluation import rag_runner as rr
args = rr.RunnerArgs(repo_root=Path("."), expectations_path="e", expectations_sha256="a" * 64, corpus_state="v4",
                     dev_path=Path("d"), corpus_dir=Path("c"), evidence_dir=Path("ev"), backup_path=Path("b"),
                     owner_id=3, run_id="run-1")
rr.real_deps().open_scratch(args, types.SimpleNamespace(), types.SimpleNamespace()).close()
from sqlalchemy.orm import configure_mappers
configure_mappers()
print("MAPPERS_OK")
"""


def test_the_scratch_initialisation_registers_every_model_the_orm_relationships_name():
    """The runner is a standalone process: nothing like ``app.main`` imports the models for it. ``Message`` names
    ``Conversation`` in a relationship, so without that model registered the first ORM statement
    (``register_request``) fails with ``InvalidRequestError`` while the mappers configure. A fresh interpreter is
    needed because the models already imported by other tests would hide the gap. No database is contacted
    (``create_engine`` is replaced) and no provider or embedder is created."""
    import os
    import subprocess
    import sys

    env = {"DATABASE_URL": "postgresql://u:p@localhost/x", "SECRET_KEY": "k" * 40, "CHAT_DAILY_TOKEN_LIMIT": "10000000",
           "PYTHONDONTWRITEBYTECODE": "1", "PATH": os.environ.get("PATH", "")}
    for name in ("SYSTEMROOT", "TEMP", "TMP"):  # a Windows interpreter needs these to start
        if name in os.environ:
            env[name] = os.environ[name]
    done = subprocess.run([sys.executable, "-c", _MAPPER_SCRIPT], capture_output=True, text=True, env=env,
                          cwd=str(Path(__file__).resolve().parents[1]), check=False)
    assert done.returncode == 0 and "MAPPERS_OK" in done.stdout, (done.returncode, done.stderr[-400:])
