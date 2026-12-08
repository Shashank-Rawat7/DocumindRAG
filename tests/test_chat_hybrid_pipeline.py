"""CP6.2: the pipeline's use of the hybrid prompt, and the tools that refuse it.

Run with ``--noconftest``: no database, network or model. The prompt builders, citation
resolution and the pipeline graph are the real ones; the database services are recorders. The
activation lock is opened by monkeypatch only. Nothing here shows how a real model answers, or
what PostgreSQL stores.
"""

from __future__ import annotations

import dataclasses
import hashlib
import logging
from types import SimpleNamespace

import pytest
from pydantic import SecretStr

from app.core import chat_config
from app.core.chat_config import PROMPT_TOKEN_BUDGET, ChatSettings
from app.rag import chat_error_codes as codes
from app.rag import chat_pipeline as pipeline
from app.rag import chat_smoke_cli
from app.rag.chat_prompt import (
    HISTORY_SYSTEM_RULE,
    HYBRID_SYSTEM_PROMPT,
    SYSTEM_PROMPT_V1,
    NoUsableContextError,
    PromptBuildError,
    PromptSource,
    build_general_prompt,
    build_hybrid_prompt,
    build_prompt,
)
from app.rag.chat_provider import ProviderResult, ProviderResultKind
from app.rag.evaluation import rag_runner
from tests.chat_fakes import ScriptedProvider
from tests.test_chat_general_answers import USAGE, FakeDb, Services, chunk
from tests.test_evaluation_rag_runner import args as runner_args
from tests.test_evaluation_rag_runner import make_deps

QUESTION = "SECRET-QUESTION how are heaps and tries different?"
ANSWER = (
    "SECRET-ANSWER A heap is a tree [1].\n"
    "General knowledge (not from your documents):\n"
    "A trie indexes prefixes."
)

# From the pipeline before CP6.2 (commit 3711063), for the scenario in ``ask()``.
PRE_CP62_PROMPT_SHA256 = (
    "2303e574bc525009bcb7802b791ff19dfb799d2aa9e3be12443974fd66c467b8"
)
PRE_CP62_RESERVATION = 1514
PRE_CP62_PUBLISH = "('SECRET-QUESTION how are heaps and tries different?', 'SECRET-ANSWER A heap is a tree [1].\\nGeneral knowledge (not from your documents):\\nA trie indexes prefixes.', 50, 20, [(1, 1)], [100, 101], ['assistant_content', 'citations', 'completion_tokens', 'prompt_tokens', 'retrieved_chunks', 'user_content'])"


@pytest.fixture
def services(monkeypatch):
    found = Services(monkeypatch)
    found.chunks = [chunk("first source text", 0), chunk("second source text", 1)]
    return found


@pytest.fixture
def unlocked(monkeypatch):
    """Test only: stands in for the reviewed code change that would approve activation."""
    monkeypatch.setattr(chat_config, "HYBRID_ANSWERS_ACTIVATION_APPROVED", True)


def completed(text=ANSWER):
    return ProviderResult(ProviderResultKind.COMPLETED, content=text, usage=USAGE)


def ask(*, script=None, history=None, question=QUESTION, **flags):
    provider = ScriptedProvider(script or [completed()])
    result = pipeline.run_chat_pipeline(
        FakeDb(),
        owner_id=1,
        request_id=2,
        question=question,
        provider=provider,
        settings=ChatSettings(SecretStr("k"), 10_000_000, "m", **flags),
        embedder=SimpleNamespace(embedding_id="emb", embed_query=lambda text: [0.0]),
        sleep=lambda seconds: None,
        history=history,
    )
    return result, provider


def identities(prompt):
    return [(source.marker, source.chunk.chunk_id) for source in prompt.sources]


def assert_sent(services, provider, expected):
    assert provider.calls == [(expected.system_message, expected.user_message)]
    assert services.reserved == [expected.reservation_tokens]


def assert_publish_arguments(services, prompt, citations=(1,)):
    [call] = services.published
    assert set(call) == {
        "user_content",
        "assistant_content",
        "prompt_tokens",
        "completion_tokens",
        "citations",
        "retrieved_chunks",
    }  # no attribution
    assert call["user_content"] == QUESTION
    assert call["assistant_content"] == ANSWER
    assert [c.marker for c in call["citations"]] == list(citations)
    assert call["retrieved_chunks"] == tuple(s.chunk for s in prompt.sources)
    return call


def prompt_log(caplog):
    return [r.getMessage() for r in caplog.records if " prompt=" in r.getMessage()]


# ---------- disabled: exactly as before ----------


def test_disabled_sends_reserves_and_publishes_exactly_as_before(
    services, monkeypatch, caplog
):
    def forbidden(*args, **kwargs):
        raise AssertionError("hybrid answers are off")

    monkeypatch.setattr(pipeline, "build_hybrid_prompt", forbidden)
    with caplog.at_level(logging.DEBUG):
        result, provider = ask()
    expected = build_prompt(QUESTION, services.chunks)
    assert result.outcome is pipeline.PipelineOutcome.ANSWERED
    assert_sent(services, provider, expected)
    assert_publish_arguments(services, expected)
    assert prompt_log(caplog) == []


def test_disabled_matches_values_recorded_from_the_code_before_cp6_2(services):
    # Recorded by running this scenario against the pre-CP6.2 pipeline.
    _, provider = ask()
    [(system, user)] = provider.calls
    digest = hashlib.sha256(f"{system}\0{user}".encode()).hexdigest()
    [call] = services.published
    assert digest == PRE_CP62_PROMPT_SHA256
    assert services.reserved == [PRE_CP62_RESERVATION]
    assert (
        repr(
            (
                call["user_content"],
                call["assistant_content"],
                call["prompt_tokens"],
                call["completion_tokens"],
                [(c.marker, c.ordinal) for c in call["citations"]],
                [c.chunk_id for c in call["retrieved_chunks"]],
                sorted(call),
            )
        )
        == PRE_CP62_PUBLISH
    )


# ---------- enabled ----------


def test_hybrid_is_sent_when_it_keeps_the_same_sources(services, unlocked, caplog):
    with caplog.at_level(logging.INFO):
        result, provider = ask(hybrid_answers_enabled=True)
    expected = build_hybrid_prompt(QUESTION, services.chunks)
    document = build_prompt(QUESTION, services.chunks)
    assert result.outcome is pipeline.PipelineOutcome.ANSWERED
    assert expected.system_message == HYBRID_SYSTEM_PROMPT
    assert identities(expected) == identities(document) == [(1, 100), (2, 101)]
    assert expected.user_message == document.user_message
    assert_sent(services, provider, expected)
    assert_publish_arguments(services, expected)
    assert prompt_log(caplog) == ["chat pipeline request_id=2 prompt=hybrid"]
    assert "SECRET" not in caplog.text


def test_publishing_and_citations_are_the_same_as_for_a_document_answer(
    monkeypatch, unlocked
):
    published = []
    for hybrid in (False, True):
        services = Services(monkeypatch)
        services.chunks = [chunk("first source text", 0), chunk("second", 1)]
        ask(hybrid_answers_enabled=hybrid, script=[completed("A [2] B [1] C [9]")])
        published.append(services.published)
    assert published[0] == published[1]


def lost_source_chunks():
    """Four chunks that V1 renders and the hybrid prompt cannot all hold."""
    for size in range(1500, 3000, 10):
        chunks = [
            chunk(f"{index} " + "word " * (size // 5), index) for index in range(4)
        ]
        document = build_prompt(QUESTION, chunks)
        hybrid = build_hybrid_prompt(QUESTION, chunks)
        if len(document.sources) == 4 and len(hybrid.sources) == 3:
            return chunks
    raise AssertionError("no size separates the two prompts")


def test_losing_even_one_source_selects_the_document_prompt(services, unlocked, caplog):
    services.chunks = lost_source_chunks()
    with caplog.at_level(logging.INFO):
        result, provider = ask(hybrid_answers_enabled=True)
    expected = build_prompt(QUESTION, services.chunks)
    assert result.outcome is pipeline.PipelineOutcome.ANSWERED
    assert expected.system_message == SYSTEM_PROMPT_V1
    assert_sent(services, provider, expected)
    assert_publish_arguments(services, expected)
    assert prompt_log(caplog) == [
        "chat pipeline request_id=2 prompt=document hybrid_unused=fewer_sources"
    ]


@pytest.mark.parametrize("change", ["order", "identity", "marker"])
def test_the_same_number_of_different_sources_is_not_enough(
    services, unlocked, monkeypatch, change
):
    def altered(question, chunks):
        built = build_hybrid_prompt(question, chunks)
        first, second = built.sources
        sources = {
            "order": (
                PromptSource(1, second.chunk),
                PromptSource(2, first.chunk),
            ),
            "identity": (first, PromptSource(2, chunk("another", 7))),
            "marker": (first, PromptSource(3, second.chunk)),
        }[change]
        return dataclasses.replace(built, sources=sources)

    monkeypatch.setattr(pipeline, "build_hybrid_prompt", altered)
    _, provider = ask(hybrid_answers_enabled=True)
    assert_sent(services, provider, build_prompt(QUESTION, services.chunks))


@pytest.mark.parametrize("error", [NoUsableContextError, PromptBuildError])
def test_an_expected_fitting_failure_selects_the_document_prompt(
    services, unlocked, monkeypatch, caplog, error
):
    def cannot_fit(question, chunks):
        raise error("SECRET-DETAIL")

    monkeypatch.setattr(pipeline, "build_hybrid_prompt", cannot_fit)
    with caplog.at_level(logging.INFO):
        result, provider = ask(hybrid_answers_enabled=True)
    assert result.outcome is pipeline.PipelineOutcome.ANSWERED
    assert_sent(services, provider, build_prompt(QUESTION, services.chunks))
    assert prompt_log(caplog) == [
        "chat pipeline request_id=2 prompt=document hybrid_unused=" + error.__name__
    ]
    assert "SECRET" not in caplog.text


@pytest.mark.parametrize(
    "question, text, error",
    [
        ("What is this?", "क" * 2545, NoUsableContextError),
        ("😀" * 1350, "short text", PromptBuildError),
    ],
    ids=["chunk-too-large", "question-too-long"],
)
def test_real_inputs_only_the_document_prompt_can_hold(
    services, unlocked, question, text, error
):
    services.chunks = [chunk(text, 0)]
    with pytest.raises(error):
        build_hybrid_prompt(question, services.chunks)
    result, provider = ask(hybrid_answers_enabled=True, question=question)
    assert result.outcome is pipeline.PipelineOutcome.ANSWERED
    assert_sent(services, provider, build_prompt(question, services.chunks))


@pytest.mark.parametrize("error", [RuntimeError, TypeError, KeyError, ValueError])
def test_an_unexpected_error_is_not_turned_into_a_fallback(
    services, unlocked, monkeypatch, caplog, error
):
    def broken(question, chunks):
        raise error("SECRET-DETAIL")

    monkeypatch.setattr(pipeline, "build_hybrid_prompt", broken)
    with caplog.at_level(logging.INFO):
        result, provider = ask(hybrid_answers_enabled=True)
    assert result.outcome is pipeline.PipelineOutcome.FAILED
    assert result.failure_kind is pipeline.FailureKind.UNEXPECTED
    assert services.failed == [codes.INTERNAL_ERROR]
    assert provider.calls == [] and services.reserved == []
    assert f"request_id=2 unexpected {error.__name__}" in caplog.text
    assert prompt_log(caplog) == [] and "SECRET" not in caplog.text


@pytest.mark.parametrize("hybrid", [False, True])
@pytest.mark.parametrize("chunks", [[], [chunk("x " * 20000, 0)]], ids=["none", "huge"])
def test_without_a_usable_chunk_it_is_still_no_context(
    services, unlocked, hybrid, chunks
):
    services.chunks = chunks
    result, provider = ask(hybrid_answers_enabled=hybrid)
    assert result.error_code == codes.NO_CONTEXT
    assert services.failed == [codes.NO_CONTEXT]
    assert provider.calls == [] and services.reserved == [] and services.published == []


@pytest.mark.parametrize("has_documents", [False, True])
def test_with_general_answers_too_no_chunk_is_general_with_or_without_documents(
    services, unlocked, monkeypatch, has_documents
):
    monkeypatch.setattr(chat_config, "GENERAL_ANSWERS_ACTIVATION_APPROVED", True)
    flags = {"hybrid_answers_enabled": True, "general_answers_enabled": True}
    services.chunks = []
    services.owners_with_documents = {1} if has_documents else set()
    result, provider = ask(**flags)
    assert result.outcome is pipeline.PipelineOutcome.ANSWERED
    assert_sent(services, provider, build_general_prompt(QUESTION))
    assert services.ownership_checks == []  # it would not change the answer
    [call] = services.published
    assert call["citations"] == () and call["retrieved_chunks"] == ()
    assert call["attribution"].answer_source.value == "general"

    services.chunks = [chunk()]
    services.reserved.clear()
    _, provider = ask(**flags)
    assert_sent(services, provider, build_hybrid_prompt(QUESTION, services.chunks))


def test_retrieved_chunks_the_answer_does_not_use_are_not_cited(services, unlocked):
    reply = (
        "The sources do not cover this.\n"
        "General knowledge (not from your documents):\n"
        "Paris is the capital of France."
    )
    _, provider = ask(hybrid_answers_enabled=True, script=[completed(reply)])
    assert_sent(services, provider, build_hybrid_prompt(QUESTION, services.chunks))
    [call] = services.published
    assert call["assistant_content"] == reply and call["citations"] == ()
    assert "attribution" not in call


def test_history_is_added_to_the_general_prompt_when_nothing_is_retrieved(
    services, unlocked, monkeypatch
):
    monkeypatch.setattr(chat_config, "GENERAL_ANSWERS_ACTIVATION_APPROVED", True)
    services.chunks = []
    services.owners_with_documents = {1}
    _, provider = ask(
        hybrid_answers_enabled=True,
        general_answers_enabled=True,
        history=lambda db, *, owner_id, token_budget: "earlier turn\n",
    )
    general = build_general_prompt(QUESTION)
    assert provider.calls == [
        (
            general.system_message + HISTORY_SYSTEM_RULE,
            "earlier turn\n\n" + general.user_message,
        )
    ]


@pytest.mark.parametrize("lose_a_source", [False, True])
def test_history_is_added_to_whichever_prompt_was_selected(
    services, unlocked, lose_a_source
):
    if lose_a_source:
        services.chunks = lost_source_chunks()
        selected = build_prompt(QUESTION, services.chunks)
    else:
        selected = build_hybrid_prompt(QUESTION, services.chunks)
    budgets = []

    def history(db, *, owner_id, token_budget):
        budgets.append(token_budget)
        return "word " * (token_budget // 3) + "\n"

    result, provider = ask(hybrid_answers_enabled=True, history=history)
    [(system, user)] = provider.calls
    assert result.outcome is pipeline.PipelineOutcome.ANSWERED
    assert budgets and budgets[0] > 0
    assert system == selected.system_message + HISTORY_SYSTEM_RULE
    assert user.endswith(selected.user_message)
    [reserved] = services.reserved
    assert selected.reservation_tokens < reserved
    assert reserved <= PROMPT_TOKEN_BUDGET + chat_config.MAX_COMPLETION_TOKENS
    [call] = services.published
    assert call["retrieved_chunks"] == tuple(s.chunk for s in selected.sources)


def test_a_rate_limit_retry_sends_the_same_hybrid_prompt(services, unlocked):
    limited = ProviderResult(
        ProviderResultKind.RATE_LIMITED,
        error_code=codes.PROVIDER_RATE_LIMITED,
        retry_after_ms=10,
    )
    result, provider = ask(hybrid_answers_enabled=True, script=[limited, completed()])
    expected = build_hybrid_prompt(QUESTION, services.chunks)
    assert result.outcome is pipeline.PipelineOutcome.ANSWERED
    assert provider.calls == [(expected.system_message, expected.user_message)] * 2
    assert services.reserved == [expected.reservation_tokens] * 2
    assert services.retrieved == 1


def test_a_replay_builds_no_prompt(services, unlocked, monkeypatch):
    def forbidden(*args, **kwargs):
        raise AssertionError("a replay builds nothing")

    monkeypatch.setattr(pipeline, "build_prompt", forbidden)
    monkeypatch.setattr(pipeline, "build_hybrid_prompt", forbidden)
    replay = pipeline.PipelineResult(pipeline.PipelineOutcome.IN_PROGRESS_ELSEWHERE)
    monkeypatch.setattr(pipeline, "_recovery_to_result", lambda recovered: replay)
    result, provider = ask(hybrid_answers_enabled=True)
    assert result is replay and provider.calls == [] and services.retrieved == 0


# ---------- the tools that rebuild the document prompt refuse ----------


def test_the_c11_runner_refuses_before_any_provider_or_input():
    deps, log, *_ = make_deps()
    deps = dataclasses.replace(
        deps,
        load_settings=lambda: SimpleNamespace(
            model="m", daily_token_limit=10_000_000, hybrid_answers_enabled=True
        ),
    )
    out = rag_runner.run_c11(runner_args(), deps)
    assert out.exit_code == rag_runner.EXIT_REFUSED
    assert out.code == "HYBRID_ANSWERS_ENABLED"
    assert log.calls == []


def smoke_preflight(monkeypatch, tmp_path, hybrid):
    def forbidden(*args, **kwargs):
        raise AssertionError("nothing after the settings check may run")

    monkeypatch.setenv("HF_HUB_OFFLINE", "1")
    monkeypatch.setattr(chat_smoke_cli, "static_failures", lambda *a, **k: [])
    names = [f.name for f in dataclasses.fields(chat_smoke_cli.Deps)]
    deps = chat_smoke_cli.Deps(**{name: forbidden for name in names})
    deps.runtime_loader = lambda: SimpleNamespace(upload_dir="u", upload_root=tmp_path)
    deps.filesystem_inspector = lambda *a: None
    deps.settings_loader = lambda: SimpleNamespace(
        general_answers_enabled=False, hybrid_answers_enabled=hybrid
    )
    return chat_smoke_cli.run_preflight_stage(
        chat_smoke_cli.DEFAULT_CONTRACT,
        "db",
        deps,
        environ={},
        cwd=tmp_path,
        repo_root=tmp_path,
    )


def test_the_smoke_preflight_refuses_before_database_or_provider(monkeypatch, tmp_path):
    pre = smoke_preflight(monkeypatch, tmp_path, True)
    assert pre.ok is False and pre.failed_stage == "chat_settings"
    last = pre.checks[-1]
    assert (last.name, last.ok, last.detail) == (
        "chat_settings_and_tracing_guard",
        False,
        "hybrid_answers_enabled",
    )


def test_the_smoke_preflight_settings_check_passes_when_off(monkeypatch, tmp_path):
    # It stops at the next side effect (the database, refused here).
    pre = smoke_preflight(monkeypatch, tmp_path, False)
    assert pre.failed_stage == "database"
