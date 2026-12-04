"""Cold-start timing instrumentation (app/core/timing.py and its call sites).

The embedder tests use a fake tokenizer and a tiny random BERT (nothing is downloaded), the
provider tests use httpx.MockTransport, and the pipeline tests run against documind_test.
"""
import hashlib
import json
import logging
import re
import threading
import types
import zlib

import groq
import httpx
import numpy as np
import pytest
from pydantic import SecretStr
from transformers import BertConfig, BertModel

from app.core import timing
from app.core.chat_config import ChatSettings
from app.core.database import SessionLocal
from app.core.timing import chat_request_context, log_timing, timed
from app.rag.chat_pipeline import PipelineOutcome, run_chat_pipeline
from app.rag.chat_provider import ProviderResultKind, ProviderUsage, completed, rate_limited
from app.rag.chat_provider_groq import GroqChatProvider
from app.rag.embedder import (
    EMBEDDING_DIM,
    Embedder,
    EmbedderConfig,
    EmbedderUnavailableError,
    EmbeddingInputTooLongError,
    load_pinned_model,
)
from tests.chat_fakes import ScriptedProvider
from tests.chat_pipeline_db import execute, make_request, make_user

LOGGER = "documind.timing"
REVISION = "a" * 40
QUESTION = "QUESTION-MARKER what is stored"
ANSWER = "ANSWER-MARKER"
CHUNK = "CHUNK-MARKER"
SECRET_EXC = "EXCEPTION-MARKER postgresql://u:p@host/db"
KEY = "gsk_KEY-MARKER"
SYSTEM = "SYSTEM-MARKER"
MARKERS = ("MARKER", "postgresql://", "Bearer")

_LINE = re.compile(
    r"timing stage=[a-z_.]+ duration_ms=\d+\.\d{3} status=(ok|error)"
    r"( chat_request_id=\d+)?( error_type=\w+)?( [a-z_]+=\d+)*"
)


@pytest.fixture
def log(caplog):
    caplog.set_level(logging.DEBUG, logger=LOGGER)
    return caplog


def lines(caplog):
    found = [r.getMessage() for r in caplog.records if r.name == LOGGER]
    for line in found:
        assert _LINE.fullmatch(line), line  # nothing but the documented fields, ever
    return found


def parsed(caplog):
    return [dict(part.split("=", 1) for part in line.split()[1:]) for line in lines(caplog)]


def stages(caplog):
    return [entry["stage"] for entry in parsed(caplog)]


def assert_no_markers(text):
    for marker in MARKERS:
        assert marker not in text


# ---------------------------------------------------------------- the helper


def test_success_logs_stage_duration_and_counts(log, monkeypatch):
    clock = iter([10.0, 10.25])
    monkeypatch.setattr(timing, "perf_counter", lambda: next(clock))
    with timed("unit.work") as counts:
        counts["chunk_count"] = 4
    assert lines(log) == ["timing stage=unit.work duration_ms=250.000 status=ok chunk_count=4"]


@pytest.mark.parametrize("error", [ValueError(SECRET_EXC), KeyboardInterrupt(SECRET_EXC)])
def test_failure_logs_duration_and_propagates_the_same_exception(log, error):
    with pytest.raises(type(error)) as caught:
        with timed("unit.fail"):
            raise error
    assert caught.value is error
    assert error.__cause__ is None and error.__context__ is None
    (entry,) = parsed(log)
    assert entry["status"] == "error" and entry["error_type"] == type(error).__name__
    assert float(entry["duration_ms"]) >= 0
    assert_no_markers(log.text)


def test_only_real_ints_are_written(log):
    log_timing(
        "unit.counts",
        1.0,
        good=3,
        text=QUESTION,
        number=1.5,
        flag=True,
        missing=None,
        obj=object(),
    )
    assert lines(log) == ["timing stage=unit.counts duration_ms=1.000 status=ok good=3"]


def test_a_logging_failure_changes_nothing(monkeypatch):
    def broken(*args, **kwargs):
        raise RuntimeError("handler broke")

    monkeypatch.setattr(timing.logger, "info", broken)
    with timed("unit.quiet"):
        value = 41 + 1
    assert value == 42
    error = ValueError("original")
    with pytest.raises(ValueError) as caught:
        with timed("unit.quiet"):
            raise error
    assert caught.value is error


def test_disabled_timing_writes_nothing(log):
    with timed("unit.off", enabled=False) as counts:
        counts["chunk_count"] = 1
    assert lines(log) == []


def test_request_id_is_scoped_to_the_context(log):
    with chat_request_context(7):
        log_timing("unit.inside", 1.0)
        with chat_request_context(8):
            log_timing("unit.nested", 1.0)
        log_timing("unit.after_nested", 1.0)
    with pytest.raises(RuntimeError), chat_request_context(9):
        raise RuntimeError
    log_timing("unit.outside", 1.0)
    assert [e.get("chat_request_id") for e in parsed(log)] == ["7", "8", "7", None]


def test_concurrent_timings_keep_their_own_request_ids(log):
    count = 16
    barrier = threading.Barrier(count)
    errors = []

    def work(k):
        try:
            with chat_request_context(k):
                barrier.wait(timeout=10)
                for _ in range(25):
                    with timed("unit.concurrent") as counts:
                        counts["worker"] = k
        except Exception as exc:  # reported below
            errors.append(exc)

    threads = [threading.Thread(target=work, args=(k,)) for k in range(count)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()
    entries = parsed(log)
    assert errors == [] and len(entries) == count * 25
    assert all(e["chat_request_id"] == e["worker"] for e in entries)


# ---------------------------------------------------------------- embedder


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


def make_embedder(loader=None):
    model = tiny_model()
    return Embedder(
        EmbedderConfig("test/tiny", REVISION, 1),
        loader=loader or (lambda config: (WordTokenizer(), model)),
    )


QUERY_STAGES = [
    "query_embed.lock_wait",
    "query_embed.tokenize",
    "query_embed.forward",
]


def test_first_query_logs_load_stages_and_later_queries_do_not(log):
    embedder = make_embedder()
    embedder.embed_query(QUESTION)
    assert stages(log) == [
        "embedder.load_lock_wait",
        "embedder.validate",
        "embedder.load_total",
        "query_embed.lock_wait",
        "query_embed.tokenize",
        "query_embed.forward",
        "embedder.first_forward",
        "query_embed.total",
    ]
    assert parsed(log)[4]["token_count"] == "7"  # 2 special + "query:" + 4 words
    log.clear()
    embedder.embed_query(QUESTION)
    assert stages(log) == [*QUERY_STAGES, "query_embed.total"]
    assert_no_markers(log.text)


def test_passages_log_the_first_forward_pass_only(log):
    embedder = make_embedder()
    embedder.embed_passages([CHUNK, CHUNK])
    assert "embedder.first_forward" in stages(log)
    assert not [s for s in stages(log) if s.startswith("query_embed")]
    log.clear()
    embedder.embed_passages([CHUNK])
    embedder.embed_query("q")
    assert stages(log) == [*QUERY_STAGES, "query_embed.total"]
    assert_no_markers(log.text)


def test_timing_does_not_change_the_vector():
    embedder = make_embedder()
    traced = embedder.embed_query("alpha beta")
    plain = embedder._embed(["query: alpha beta"])[0]
    np.testing.assert_allclose(traced, plain, atol=1e-6)


def test_failed_load_is_timed_reraised_and_retried(log):
    attempts = []
    model = tiny_model()
    error = EmbedderUnavailableError(SECRET_EXC)

    def flaky(config):
        attempts.append(1)
        if len(attempts) == 1:
            raise error
        return WordTokenizer(), model

    embedder = make_embedder(flaky)
    with pytest.raises(EmbedderUnavailableError) as caught:
        embedder.embed_query(QUESTION)
    assert caught.value is error and not embedder.is_loaded
    failed = {e["stage"]: e.get("error_type") for e in parsed(log)}
    assert failed["embedder.load_total"] == "EmbedderUnavailableError"
    assert failed["query_embed.total"] == "EmbedderUnavailableError"
    log.clear()
    embedder.embed_query(QUESTION)
    assert "embedder.first_forward" in stages(log)
    assert_no_markers(log.text)


def test_over_long_input_still_raises(log):
    with pytest.raises(EmbeddingInputTooLongError):
        make_embedder().embed_query("w " * 600)
    assert "query_embed.forward" not in stages(log)


def test_concurrent_first_queries_load_once(log):
    loads = []
    model = tiny_model()

    def loader(config):
        loads.append(1)
        return WordTokenizer(), model

    embedder = make_embedder(loader)
    errors = []

    def work():
        try:
            embedder.embed_query("hello")
        except Exception as exc:  # reported below
            errors.append(exc)

    threads = [threading.Thread(target=work) for _ in range(8)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()
    seen = stages(log)
    assert errors == [] and len(loads) == 1
    assert seen.count("embedder.load_total") == 1
    assert seen.count("embedder.first_forward") == 1
    assert seen.count("query_embed.total") == 8


def test_pinned_loader_times_imports_tokenizer_and_weights(log, monkeypatch):
    import transformers

    model = tiny_model()
    tokenizer = WordTokenizer()
    for name, value in (("AutoTokenizer", tokenizer), ("AutoModel", model)):
        fake = types.SimpleNamespace(from_pretrained=lambda *a, _v=value, **k: _v)
        monkeypatch.setattr(transformers, name, fake)
    config = EmbedderConfig("test/tiny", REVISION, 1)
    assert load_pinned_model(config) == (tokenizer, model)
    assert stages(log) == [
        "embedder.import_torch",
        "embedder.import_transformers",
        "embedder.load_tokenizer",
        "embedder.load_weights",
    ]


def test_pinned_loader_failure_keeps_its_wrapping(log, monkeypatch):
    import transformers

    def missing(*args, **kwargs):
        raise OSError(SECRET_EXC)

    monkeypatch.setattr(
        transformers, "AutoTokenizer", types.SimpleNamespace(from_pretrained=missing)
    )
    with pytest.raises(EmbedderUnavailableError) as caught:
        load_pinned_model(EmbedderConfig("test/tiny", REVISION, 1))
    assert isinstance(caught.value.__cause__, OSError)
    assert parsed(log)[-1]["error_type"] == "OSError"
    assert_no_markers(log.text)


# ---------------------------------------------------------------- Groq provider


def settings():
    return ChatSettings(
        groq_api_key=SecretStr(KEY), daily_token_limit=10_000_000, model="m"
    )


def response_body(**usage):
    return {
        "choices": [
            {
                "index": 0,
                "finish_reason": "stop",
                "message": {"role": "assistant", "content": ANSWER},
            }
        ],
        "usage": {"prompt_tokens": 100, "completion_tokens": 20, **usage},
    }


def generate(handler):
    client = httpx.Client(transport=httpx.MockTransport(handler))
    return GroqChatProvider(settings(), http_client=client).generate(SYSTEM, QUESTION)


def test_provider_call_and_reported_timings_are_logged(log):
    payload = response_body(
        queue_time=0.5, prompt_time=0.25, completion_time=1, total_time=1.25
    )
    result = generate(lambda request: httpx.Response(200, json=payload))
    assert result.kind is ProviderResultKind.COMPLETED and result.content == ANSWER
    assert stages(log) == [
        "groq.request",
        "groq.provider.queue",
        "groq.provider.prompt",
        "groq.provider.completion",
        "groq.provider.total",
    ]
    by_stage = {e["stage"]: e for e in parsed(log)}
    assert by_stage["groq.provider.queue"]["duration_ms"] == "500.000"
    assert by_stage["groq.provider.total"]["duration_ms"] == "1250.000"
    assert by_stage["groq.provider.total"]["prompt_tokens"] == "100"
    assert_no_markers(
        "\n".join(r.getMessage() for r in log.records if r.name.startswith("documind"))
    )


@pytest.mark.parametrize(
    "value", [None, "QUESTION-MARKER", True, -1, [1], {"a": 1}, 10**400]
)
def test_unusable_provider_timings_are_skipped(log, value):
    payload = response_body(queue_time=value)
    result = generate(lambda request: httpx.Response(200, json=payload))
    assert result.kind is ProviderResultKind.COMPLETED
    assert result.usage == ProviderUsage(100, 20)
    assert stages(log) == ["groq.request"]


@pytest.mark.parametrize("content", [b"not json", b"[1]", b'{"usage": 3}'])
def test_odd_bodies_are_classified_as_before(log, content):
    result = generate(lambda request: httpx.Response(200, content=content))
    assert result.kind is ProviderResultKind.UNUSABLE
    assert stages(log) == ["groq.request"]


def test_transport_failure_is_timed_and_still_classified(log):
    def fail(request):
        raise httpx.ReadTimeout(SECRET_EXC, request=request)

    result = generate(fail)
    assert result.kind is ProviderResultKind.UNCERTAIN
    (entry,) = parsed(log)
    assert entry["stage"] == "groq.request" and entry["status"] == "error"
    assert entry["error_type"] == groq.APITimeoutError.__name__
    assert_no_markers(
        "\n".join(r.getMessage() for r in log.records if r.name.startswith("documind"))
    )


# ---------------------------------------------------------------- the pipeline


class QueryEmbedder:
    embedding_id = "emb"

    def embed_query(self, text):
        vector = np.zeros(384, dtype=np.float32)
        vector[0] = 1.0
        return vector


def seed_world():
    owner = make_user("timing@example.com")
    document = execute(
        "INSERT INTO documents (filename, owner_id, source_version, source_sha256,"
        " indexing_status, indexed_source_version, indexed_signature,"
        " indexed_embedding_id, indexed_at)"
        " VALUES ('d.txt', :o, 1, :s, 'indexed', 1, 'sig', 'emb', now()) RETURNING id",
        o=owner,
        s="b" * 64,
    ).scalar_one()
    text = f"{CHUNK} zero"
    vector = json.dumps([1.0] + [0.0] * 383)
    execute(
        "INSERT INTO document_chunks (document_id, chunk_index, start_offset,"
        " end_offset, text, span_sha256, embedding)"
        " VALUES (:d, 0, 0, :e, :t, :h, CAST(:v AS vector))",
        d=document,
        e=len(text),
        t=text,
        h=hashlib.sha256(text.encode()).hexdigest(),
        v=vector,
    )
    return owner


def run_pipeline(owner, request_id, provider):
    with SessionLocal() as db:
        return run_chat_pipeline(
            db,
            owner_id=owner,
            request_id=request_id,
            question=QUESTION,
            provider=provider,
            settings=settings(),
            embedder=QueryEmbedder(),
            sleep=lambda seconds: None,
        )


def test_pipeline_logs_every_stage_with_the_chat_request_id(log):
    log.set_level(logging.DEBUG)
    owner = seed_world()
    rid = make_request(owner)
    provider = ScriptedProvider([completed(f"{ANSWER} [1]", ProviderUsage(50, 20))])
    assert run_pipeline(owner, rid, provider).outcome is PipelineOutcome.ANSWERED
    assert stages(log) == [
        "chat.graph_compile",
        "chat.recovery",
        "chat.embedding",
        "chat.retrieval",
        "chat.prompt_build",
        "chat.quota_reservation",
        "chat.persist.mark_started",
        "chat.llm_invocation",
        "chat.citation_validation",
        "chat.persist.publish",
        "chat.graph_execution",
    ]
    entries = parsed(log)
    assert {e.get("chat_request_id") for e in entries} == {str(rid)}
    assert {e["status"] for e in entries} == {"ok"}
    assert entries[3]["chunk_count"] == "1"
    assert int(entries[4]["reservation_tokens"]) > 0
    assert_no_markers(log.text)


def test_pipeline_provider_exception_is_timed_and_settled_as_before(log):
    log.set_level(logging.DEBUG)
    owner = seed_world()
    rid = make_request(owner)
    result = run_pipeline(owner, rid, ScriptedProvider([RuntimeError(SECRET_EXC)]))
    assert result.outcome is PipelineOutcome.FAILED
    by_stage = {e["stage"]: e for e in parsed(log)}
    assert by_stage["chat.llm_invocation"]["error_type"] == "RuntimeError"
    assert "chat.persist.fail_after_generation" in by_stage
    assert by_stage["chat.graph_execution"]["status"] == "ok"
    assert_no_markers(log.text)


def test_pipeline_retry_times_the_wait_and_both_calls(log):
    owner = seed_world()
    rid = make_request(owner)
    provider = ScriptedProvider(
        [rate_limited(0), completed(f"{ANSWER} [1]", ProviderUsage(50, 20))]
    )
    assert run_pipeline(owner, rid, provider).outcome is PipelineOutcome.ANSWERED
    seen = stages(log)
    assert seen.count("chat.llm_invocation") == 2
    assert seen.count("chat.rate_limit_wait") == 1
    assert "chat.persist.mark_rate_limited" in seen


def test_a_pipeline_run_leaves_no_request_id_behind(log):
    owner = seed_world()
    run_pipeline(owner, make_request(owner), ScriptedProvider([completed("Ok [1].")]))
    log.clear()
    log_timing("unit.after", 1.0)
    assert "chat_request_id" not in parsed(log)[0]
