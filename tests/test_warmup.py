"""Start-up warm-up of the embedding model (app/rag/warmup.py and the lifespan in app/main.py).

A fake loader with a tiny random BERT stands in for the real model: nothing is downloaded and no
external service is called.
"""
import logging
import threading
import zlib
from types import SimpleNamespace

import pytest
from fastapi.testclient import TestClient
from transformers import BertConfig, BertModel

from app import main as main_module
from app.core.config import Settings
from app.rag import embedder as embedder_module
from app.rag import warmup
from app.rag.embedder import (
    EMBEDDING_DIM,
    Embedder,
    EmbedderConfig,
    EmbedderUnavailableError,
    get_embedder,
)

HEALTH = "/api/v1/health"
REVISION = "a" * 40
SECRET = "EXCEPTION-MARKER C:/private/path"
TIMEOUT = 10


class WordTokenizer:
    is_fast = True
    pad_token_id = 1
    model_input_names = ["input_ids", "attention_mask"]

    def __call__(self, text, **kwargs):
        ids = [3 + zlib.crc32(w.encode()) % 997 for w in text.split()]
        return {"input_ids": [0, *ids, 2]}


def tiny_model():
    config = BertConfig(
        vocab_size=1000,
        hidden_size=EMBEDDING_DIM,
        num_hidden_layers=1,
        num_attention_heads=4,
        intermediate_size=64,
        max_position_embeddings=512,
        pad_token_id=1,
        attn_implementation="sdpa",
    )
    return BertModel(config, add_pooling_layer=False).eval()


class FakeLoader:
    """Counts loads. It can block until released, and fail its first ``failures`` calls."""

    def __init__(self, *, block=False, failures=0):
        self.calls = 0
        self.failures = failures
        self.entered = threading.Event()
        self.release = threading.Event()
        if not block:
            self.release.set()
        self._model = tiny_model()

    def __call__(self, config):
        self.calls += 1
        self.entered.set()
        assert self.release.wait(TIMEOUT), "the test never released the loader"
        if self.calls <= self.failures:
            raise EmbedderUnavailableError(SECRET)
        return WordTokenizer(), self._model


class SignallingLock:
    """The embedder's load lock, telling the test when a second thread asks for it."""

    def __init__(self):
        self._lock = threading.Lock()
        self._asked = 0
        self.second_asked = threading.Event()

    def __enter__(self):
        self._asked += 1
        if self._asked == 2:
            self.second_asked.set()
        self._lock.acquire()

    def __exit__(self, *exc_info):
        self._lock.release()


def install(monkeypatch, loader):
    """Make ``loader``'s embedder the process-wide singleton."""
    embedder = Embedder(EmbedderConfig("test/tiny", REVISION, 1), loader=loader)
    monkeypatch.setattr(embedder_module, "_EMBEDDER", embedder)
    return embedder


@pytest.fixture
def threads(monkeypatch):
    """The warm-up threads that application start-up creates, with warm-up enabled."""
    created = []

    def start():
        created.append(warmup.start_embedding_warmup())
        return created[-1]

    monkeypatch.setattr(main_module.settings, "embedding_warmup_enabled", True)
    monkeypatch.setattr(main_module, "start_embedding_warmup", start)
    return created


def finish(thread):
    thread.join(TIMEOUT)
    assert not thread.is_alive()


def messages(caplog):
    return [r.getMessage() for r in caplog.records if "warm-up" in r.getMessage()]


def test_the_flag_is_off_by_default(monkeypatch):
    monkeypatch.delenv("EMBEDDING_WARMUP_ENABLED", raising=False)
    base = {"_env_file": None, "database_url": "postgresql://x/y_test", "secret_key": "k" * 32}
    assert Settings(**base).embedding_warmup_enabled is False
    monkeypatch.setenv("EMBEDDING_WARMUP_ENABLED", "true")
    assert Settings(**base).embedding_warmup_enabled is True


def test_the_test_run_itself_has_warm_up_off():
    assert main_module.settings.embedding_warmup_enabled is False


def test_disabled_start_up_loads_nothing(monkeypatch, caplog):
    loader = FakeLoader()
    embedder = install(monkeypatch, loader)
    started = []
    monkeypatch.setattr(main_module, "start_embedding_warmup", lambda: started.append(1))
    monkeypatch.setattr(main_module.settings, "embedding_warmup_enabled", False)
    caplog.set_level(logging.INFO, logger="documind")
    with TestClient(main_module.app) as client:
        assert client.get(HEALTH).status_code == 200
    assert started == [] and loader.calls == 0 and not embedder.is_loaded
    assert messages(caplog) == []


def test_enabled_start_up_loads_the_singleton_exactly_once(monkeypatch, caplog, threads):
    loader = FakeLoader()
    embedder = install(monkeypatch, loader)
    caplog.set_level(logging.INFO, logger="documind")
    with TestClient(main_module.app):
        (thread,) = threads
        assert thread.daemon and thread.name == "embedding-warmup"
        finish(thread)
    assert embedder.is_loaded and get_embedder() is embedder
    assert get_embedder().embed_query("a later question").shape == (EMBEDDING_DIM,)
    assert loader.calls == 1
    started, ready = messages(caplog)
    assert started == "embedding warm-up started"
    assert ready.startswith("embedding warm-up ready duration_ms=")
    assert float(ready.rsplit("=", 1)[1]) >= 0


def test_only_the_fixed_sentence_is_embedded(monkeypatch):
    seen = []
    fake = SimpleNamespace(embed_query=seen.append)
    monkeypatch.setattr(warmup, "get_embedder", lambda: fake)
    finish(warmup.start_embedding_warmup())
    assert seen == [warmup.WARMUP_TEXT]


def test_start_up_and_health_do_not_wait_for_the_load(monkeypatch, threads):
    loader = FakeLoader(block=True)
    embedder = install(monkeypatch, loader)
    try:
        with TestClient(main_module.app) as client:
            assert loader.entered.wait(TIMEOUT)
            assert client.get(HEALTH).status_code == 200
            assert threads[0].is_alive() and not embedder.is_loaded
            loader.release.set()
            finish(threads[0])
    finally:
        loader.release.set()
    assert embedder.is_loaded


def test_a_query_during_warm_up_shares_the_one_load(monkeypatch, threads):
    loader = FakeLoader(block=True)
    embedder = install(monkeypatch, loader)
    lock = SignallingLock()
    monkeypatch.setattr(embedder, "_load_lock", lock)
    results = []
    query = threading.Thread(
        target=lambda: results.append(get_embedder().embed_query("real question"))
    )
    try:
        with TestClient(main_module.app):
            assert loader.entered.wait(TIMEOUT)  # warm-up is inside the loader
            query.start()
            assert lock.second_asked.wait(TIMEOUT)  # the query reached the load lock
            assert results == []
            loader.release.set()
            finish(query)
            finish(threads[0])
    finally:
        loader.release.set()
    assert loader.calls == 1
    assert results[0].shape == (EMBEDDING_DIM,)


def test_a_failed_warm_up_leaves_the_app_running_and_the_next_call_retries(
    monkeypatch, caplog, threads
):
    loader = FakeLoader(failures=1)
    embedder = install(monkeypatch, loader)
    caplog.set_level(logging.INFO, logger="documind")
    with TestClient(main_module.app) as client:
        finish(threads[0])
        assert client.get(HEALTH).status_code == 200
    assert not embedder.is_loaded
    failed = messages(caplog)[-1]
    assert failed.startswith("embedding warm-up failed duration_ms=")
    assert failed.endswith("error_type=EmbedderUnavailableError")
    assert "MARKER" not in caplog.text and "private" not in caplog.text
    assert not any("warm-up ready" in m for m in messages(caplog))
    assert get_embedder().embed_query("first real question").shape == (EMBEDDING_DIM,)
    assert loader.calls == 2


def test_a_failure_to_build_the_embedder_is_only_logged(monkeypatch, caplog, threads):
    def broken():
        raise ValueError(SECRET)

    monkeypatch.setattr(warmup, "get_embedder", broken)
    caplog.set_level(logging.INFO, logger="documind")
    with TestClient(main_module.app) as client:
        finish(threads[0])
        assert client.get(HEALTH).status_code == 200
    assert messages(caplog)[-1].endswith("error_type=ValueError")
    assert "MARKER" not in caplog.text


def test_a_thread_that_cannot_start_does_not_stop_start_up(monkeypatch, caplog, threads):
    class NoThread:
        def __init__(self, **kwargs):
            pass

        def start(self):
            raise RuntimeError(SECRET)

    monkeypatch.setattr(warmup, "threading", SimpleNamespace(Thread=NoThread))
    caplog.set_level(logging.INFO, logger="documind")
    with TestClient(main_module.app) as client:
        assert client.get(HEALTH).status_code == 200
    assert threads == [None]
    assert messages(caplog)[-1].endswith("error_type=RuntimeError")
    assert "MARKER" not in caplog.text
