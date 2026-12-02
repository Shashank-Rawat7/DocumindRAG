"""C10.3 tests: the dependency chain of the future chat ask endpoint (app/api/chat_deps.py).

The real application has no ask route yet (C10.4), so these tests mount throwaway routes on
their own FastAPI app. Spies on the module's collaborators record which step ran, in what
order. Authentication and the database are real (documind_test); no Groq, no embedding model.
"""

import os
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
from fastapi import Depends, FastAPI
from fastapi.security import HTTPAuthorizationCredentials
from fastapi.testclient import TestClient
from pydantic import SecretStr
from sqlalchemy import text

from app.api import chat as chat_api
from app.api import chat_deps
from app.api.chat_errors import map_pipeline_outcome, map_registration_outcome
from app.core import chat_config
from app.core.chat_config import ChatConfigError, ChatSettings
from app.core.chat_readiness import ChatTracingEnabledError
from app.core.database import get_db
from app.core.deps import bearer_scheme, get_current_user
from app.core.rate_limit import limiter
from app.models.conversation import Conversation
from app.rag.chat_contextualization_step import ContextualizationStep
from app.rag.chat_idempotency import canonical_request_sha256
from app.rag.chat_pipeline import PipelineOutcome, PipelineResult, run_chat_pipeline
from app.rag.chat_request_registration import RegistrationOutcome, register_request
from app.rag.embedder import Embedder, EmbedderConfig
from tests.chat_fakes import ScriptedProvider
from tests.chat_pipeline_db import execute

SETTINGS = ChatSettings(
    groq_api_key=SecretStr("not-a-real-key"), daily_token_limit=1_000_000, model="m"
)
KEY = {"Idempotency-Key": "key-1"}
GOOD = {"question": "What is in my documents?"}
NOT_FOUND = {"detail": "Not found"}
DOWNSTREAM = ["ownership", "idempotency", "readiness", "embedder", "provider"]


# ---------- throwaway app ----------

chat_ask_app = FastAPI()


@chat_ask_app.post("/ask")
def ask(
    ctx=Depends(chat_deps.owned_ask),  # noqa: B008
    key=Depends(chat_deps.request_idempotency_key),  # noqa: B008
    settings=Depends(chat_deps.ready_settings),  # noqa: B008
    provider=Depends(chat_deps.chat_provider),  # noqa: B008
    embedder=Depends(chat_deps.chat_embedder),  # noqa: B008
):
    return {
        "owner_id": ctx.owner_id,
        "conversation_id": ctx.conversation_id,
        "key": key,
    }


@chat_ask_app.post("/ask-reversed")
def ask_reversed(
    embedder=Depends(chat_deps.chat_embedder),  # noqa: B008
    provider=Depends(chat_deps.chat_provider),  # noqa: B008
    settings=Depends(chat_deps.ready_settings),  # noqa: B008
    key=Depends(chat_deps.request_idempotency_key),  # noqa: B008
    ctx=Depends(chat_deps.owned_ask),  # noqa: B008
):
    return {"owner_id": ctx.owner_id}


@chat_ask_app.post("/ask-boom")
def ask_boom(provider=Depends(chat_deps.chat_provider)):  # noqa: B008
    raise RuntimeError("handler failed")


class FakeProvider(ScriptedProvider):
    def __init__(self, fail_close=False):
        super().__init__([])
        self.closed = 0
        self._fail_close = fail_close

    def close(self):
        self.closed += 1
        if self._fail_close:
            raise OSError("close failed: SECRET-CLOSE-TEXT")


class FakeEmbedder:
    embedding_id = "emb"

    def __init__(self):
        self.calls = 0

    def embed_query(self, text_):
        self.calls += 1
        vector = np.zeros(384, dtype=np.float32)
        vector[0] = 1.0
        return vector


def _spy(log, name, function):
    def wrapper(*args, **kwargs):
        log.append(name)
        return function(*args, **kwargs)

    return wrapper


@pytest.fixture
def spies(monkeypatch):
    log = []
    providers = []
    embedder = FakeEmbedder()

    def make_provider(settings):
        provider = FakeProvider()
        providers.append(provider)
        return provider

    monkeypatch.setattr(
        chat_deps,
        "validate_question",
        _spy(log, "validate", chat_deps.validate_question),
    )
    monkeypatch.setattr(
        chat_deps,
        "get_conversation",
        _spy(log, "ownership", chat_deps.get_conversation),
    )
    monkeypatch.setattr(
        chat_deps,
        "validate_idempotency_key",
        _spy(log, "idempotency", chat_deps.validate_idempotency_key),
    )
    monkeypatch.setattr(
        chat_deps, "get_ready_chat_settings", _spy(log, "readiness", lambda: SETTINGS)
    )
    monkeypatch.setattr(
        chat_deps, "get_embedder", _spy(log, "embedder", lambda: embedder)
    )
    monkeypatch.setattr(
        chat_deps, "create_chat_provider", _spy(log, "provider", make_provider)
    )
    return SimpleNamespace(log=log, providers=providers, embedder=embedder)


@pytest.fixture
def api():
    return TestClient(chat_ask_app, raise_server_exceptions=False)


def add_conversation(owner):
    return execute(
        "INSERT INTO conversations (owner_id, title) VALUES (:o, 'c') RETURNING id",
        o=owner,
    ).scalar_one()


def user_id(email):
    return execute("SELECT id FROM users WHERE email = :e", e=email).scalar_one()


# ---------- authentication ----------


def test_an_invalid_token_runs_nothing_downstream(api, spies):
    response = api.post(
        "/ask", json=GOOD, headers={**KEY, "Authorization": "Bearer not.a.jwt"}
    )
    assert response.status_code == 401
    assert spies.log == []
    assert spies.providers == []


def test_a_missing_token_runs_nothing_downstream(api, spies):
    response = api.post("/ask", json=GOOD, headers=KEY)
    assert response.status_code == 401
    assert spies.log == []


def test_authentication_comes_before_schema_validation(api, spies):
    # FastAPI resolves the authentication dependency before it reports body errors: 401, not 422.
    response = api.post("/ask", json={"question": 5}, headers=KEY)
    assert response.status_code == 401
    assert spies.log == []


# ---------- body and question validation ----------


@pytest.mark.parametrize(
    "body",
    [
        {},
        {"question": 5},
        {"question": None},
        {"question": ["q"]},
        {"question": "q", "extra": 1},
        {"question": "q", "conversation_id": "1"},
        {"question": "q", "conversation_id": True},
        {"question": "q", "conversation_id": 1.5},
    ],
)
def test_a_schema_violation_runs_no_later_step(api, spies, auth_headers, body):
    response = api.post("/ask", json=body, headers={**auth_headers, **KEY})
    assert response.status_code == 422
    assert spies.log == []
    assert spies.providers == []


@pytest.mark.parametrize(
    "question",
    ["", "   \n\t", "x" * 2001, "has\x00nul"],
    ids=["empty", "blank", "long", "nul"],
)
def test_an_invalid_question_stops_before_ownership_readiness_provider_and_embedder(
    api, spies, auth_headers, question
):
    owner = user_id("alice@example.com")
    conversation = add_conversation(owner)
    response = api.post(
        "/ask",
        json={"question": question, "conversation_id": conversation},
        headers={**auth_headers, **KEY},
    )
    assert response.status_code == 422
    assert spies.log == ["validate"]
    assert spies.providers == []
    assert spies.embedder.calls == 0


def test_the_validation_message_does_not_echo_the_question(api, spies, auth_headers):
    response = api.post(
        "/ask", json={"question": "Q" * 3000}, headers={**auth_headers, **KEY}
    )
    assert response.status_code == 422
    assert "QQQQQQQQQQ" not in response.text


# ---------- conversation ownership ----------


def test_a_foreign_conversation_is_a_neutral_404_and_builds_nothing(
    api, spies, auth_headers, make_user
):
    make_user("bob@example.com")
    foreign = add_conversation(user_id("bob@example.com"))
    response = api.post(
        "/ask",
        json={**GOOD, "conversation_id": foreign},
        headers={**auth_headers, **KEY},
    )
    assert (response.status_code, response.json()) == (404, NOT_FOUND)
    assert spies.log == ["validate", "ownership"]
    assert spies.providers == []
    assert spies.embedder.calls == 0


@pytest.mark.parametrize("missing", [999999, 2**31, 2**63, 0, -1])
def test_a_missing_or_impossible_conversation_id_gives_the_same_404(
    api, spies, auth_headers, missing
):
    response = api.post(
        "/ask",
        json={**GOOD, "conversation_id": missing},
        headers={**auth_headers, **KEY},
    )
    assert (response.status_code, response.json()) == (404, NOT_FOUND)
    assert "idempotency" not in spies.log
    assert "readiness" not in spies.log
    assert "provider" not in spies.log
    assert "embedder" not in spies.log


def test_an_owned_conversation_passes_and_runs_the_full_sequence(
    api, spies, auth_headers
):
    owner = user_id("alice@example.com")
    conversation = add_conversation(owner)
    response = api.post(
        "/ask",
        json={**GOOD, "conversation_id": conversation},
        headers={**auth_headers, **KEY},
    )
    assert response.status_code == 200
    assert response.json() == {
        "owner_id": owner,
        "conversation_id": conversation,
        "key": "key-1",
    }
    assert spies.log[:4] == ["validate", "ownership", "idempotency", "readiness"]
    assert sorted(spies.log[4:]) == ["embedder", "provider"]


@pytest.mark.parametrize(
    "body", [GOOD, {**GOOD, "conversation_id": None}], ids=["omitted", "null"]
)
def test_a_new_conversation_skips_only_the_ownership_select(
    api, spies, auth_headers, body
):
    response = api.post("/ask", json=body, headers={**auth_headers, **KEY})
    assert response.status_code == 200
    assert response.json()["conversation_id"] is None
    assert "ownership" not in spies.log
    assert spies.log[:3] == ["validate", "idempotency", "readiness"]
    assert sorted(spies.log[3:]) == ["embedder", "provider"]


# ---------- Idempotency-Key ----------


def test_a_missing_key_stops_before_readiness_provider_and_embedder(
    api, spies, auth_headers
):
    response = api.post("/ask", json=GOOD, headers=auth_headers)
    assert response.status_code == 422
    assert spies.log == ["validate"]
    assert spies.providers == []


@pytest.mark.parametrize("key", ["", "has space", "x" * 129, "bad/char", "tab\tkey"])
def test_an_invalid_key_stops_before_readiness_provider_and_embedder(
    api, spies, auth_headers, key
):
    response = api.post(
        "/ask", json=GOOD, headers={**auth_headers, "Idempotency-Key": key}
    )
    assert response.status_code == 422
    assert spies.log == ["validate", "idempotency"]
    assert spies.providers == []
    assert spies.embedder.calls == 0


def test_ownership_is_checked_before_the_key(api, spies, auth_headers, make_user):
    make_user("bob@example.com")
    foreign = add_conversation(user_id("bob@example.com"))
    response = api.post(
        "/ask", json={**GOOD, "conversation_id": foreign}, headers=auth_headers
    )
    assert response.status_code == 404
    assert "idempotency" not in spies.log


# ---------- readiness ----------


@pytest.mark.parametrize(
    "error",
    [
        ChatConfigError("GROQ_API_KEY is missing"),
        ChatTracingEnabledError("tracing is enabled by LANGSMITH_TRACING"),
    ],
    ids=["config", "tracing"],
)
def test_an_unready_chat_is_a_fixed_503_that_leaks_nothing(
    api, spies, monkeypatch, auth_headers, error
):
    def refuse():
        spies.log.append("readiness")
        raise error

    monkeypatch.setattr(chat_deps, "get_ready_chat_settings", refuse)
    response = api.post("/ask", json=GOOD, headers={**auth_headers, **KEY})
    assert response.status_code == 503
    assert response.json() == {"detail": "Chat is currently unavailable"}
    assert "GROQ" not in response.text and "LANGSMITH" not in response.text
    assert spies.log == ["validate", "idempotency", "readiness"]
    assert spies.providers == []
    assert spies.embedder.calls == 0


# ---------- ordering ----------


@pytest.mark.parametrize("path", ["/ask", "/ask-reversed"])
def test_the_order_does_not_depend_on_the_endpoint_parameter_order(
    api, spies, auth_headers, path
):
    response = api.post(path, json=GOOD, headers={**auth_headers, **KEY})
    assert response.status_code == 200
    # validate, then (no ownership: new conversation), key, readiness, then both resolvers.
    assert spies.log[:3] == ["validate", "idempotency", "readiness"]
    assert sorted(spies.log[3:]) == ["embedder", "provider"]
    assert len(spies.log) == 5  # each step ran exactly once


def test_the_provider_and_embedder_are_built_only_after_every_earlier_step(
    api, spies, auth_headers
):
    owner = user_id("alice@example.com")
    conversation = add_conversation(owner)
    api.post(
        "/ask-reversed",
        json={**GOOD, "conversation_id": conversation},
        headers={**auth_headers, **KEY},
    )
    last_gate = spies.log.index("readiness")
    assert {"embedder", "provider"} == set(spies.log[last_gate + 1 :])
    for step in ("validate", "ownership", "idempotency"):
        assert spies.log.index(step) < last_gate


# ---------- provider lifecycle ----------


def test_the_provider_is_closed_after_a_successful_request(api, spies, auth_headers):
    response = api.post("/ask", json=GOOD, headers={**auth_headers, **KEY})
    assert response.status_code == 200
    assert [p.closed for p in spies.providers] == [1]


def test_the_provider_is_closed_when_the_endpoint_raises(api, spies, auth_headers):
    response = api.post("/ask-boom", json=GOOD, headers={**auth_headers, **KEY})
    assert response.status_code == 500
    assert [p.closed for p in spies.providers] == [1]


def test_every_request_gets_its_own_provider(api, spies, auth_headers):
    api.post("/ask", json=GOOD, headers={**auth_headers, **KEY})
    api.post("/ask", json=GOOD, headers={**auth_headers, **KEY})
    assert len(spies.providers) == 2
    assert spies.providers[0] is not spies.providers[1]
    assert [p.closed for p in spies.providers] == [1, 1]


def test_a_failing_close_does_not_change_the_response(
    api, spies, monkeypatch, auth_headers, caplog
):
    provider = FakeProvider(fail_close=True)
    monkeypatch.setattr(chat_deps, "create_chat_provider", lambda settings: provider)
    response = api.post("/ask", json=GOOD, headers={**auth_headers, **KEY})
    assert response.status_code == 200
    assert provider.closed == 1
    assert "SECRET-CLOSE-TEXT" not in caplog.text
    assert "OSError" in caplog.text


def test_a_provider_without_close_is_accepted(api, spies, monkeypatch, auth_headers):
    monkeypatch.setattr(
        chat_deps, "create_chat_provider", lambda settings: ScriptedProvider([])
    )
    response = api.post("/ask", json=GOOD, headers={**auth_headers, **KEY})
    assert response.status_code == 200


def test_the_default_provider_factory_builds_the_groq_provider_without_a_network_call():
    provider = chat_deps.create_chat_provider(SETTINGS)
    try:
        assert type(provider).__name__ == "GroqChatProvider"
    finally:
        provider.close()


# ---------- embedder ----------


def test_resolving_the_embedder_does_not_load_the_model(
    api, spies, monkeypatch, auth_headers
):
    loaded = []

    def loader(config):
        loaded.append(config)
        raise AssertionError("the model must not be loaded by a dependency")

    embedder = Embedder(
        EmbedderConfig(model_id="m", revision="0" * 40, batch_size=1), loader=loader
    )
    monkeypatch.setattr(chat_deps, "get_embedder", lambda: embedder)
    response = api.post("/ask", json=GOOD, headers={**auth_headers, **KEY})
    assert response.status_code == 200
    assert embedder.is_loaded is False
    assert loaded == []


# ---------- transaction hand-off: unit level ----------


def test_the_hand_off_rolls_back_an_open_read_transaction(db):
    db.execute(text("SELECT 1"))
    assert db.in_transaction() is True
    chat_deps.end_read_transaction(db)
    assert db.in_transaction() is False


def test_the_hand_off_is_a_no_op_without_a_transaction(db):
    assert db.in_transaction() is False
    chat_deps.end_read_transaction(db)
    assert db.in_transaction() is False


def test_pending_new_work_is_neither_rolled_back_nor_discarded(db, make_user):
    make_user("alice@example.com")
    owner = user_id("alice@example.com")
    db.execute(text("SELECT 1"))
    pending = Conversation(owner_id=owner, title="unrelated work")
    db.add(pending)

    with pytest.raises(chat_deps.ChatSessionStateError):
        chat_deps.end_read_transaction(db)

    assert pending in db.new
    assert db.in_transaction() is True
    db.expunge(pending)
    chat_deps.end_read_transaction(db)
    assert db.in_transaction() is False


def test_pending_modified_work_is_not_discarded(db, make_user):
    make_user("alice@example.com")
    owner = user_id("alice@example.com")
    conversation = Conversation(owner_id=owner, title="before")
    db.add(conversation)
    db.commit()
    conversation.title = "after"
    assert conversation in db.dirty

    with pytest.raises(chat_deps.ChatSessionStateError):
        chat_deps.end_read_transaction(db)

    assert conversation in db.dirty
    assert conversation.title == "after"


def test_the_ownership_lookup_runs_in_a_transaction_that_is_closed_afterwards(
    db, make_user, monkeypatch
):
    make_user("alice@example.com")
    owner = user_id("alice@example.com")
    conversation = add_conversation(owner)
    inside = []
    real = chat_deps.get_conversation

    def probe(session, conversation_id, owner_id):
        inside.append(session.in_transaction())
        return real(session, conversation_id, owner_id)

    monkeypatch.setattr(chat_deps, "get_conversation", probe)
    assert chat_deps.owner_has_conversation(db, owner, conversation) is True
    assert inside == [True]
    assert db.in_transaction() is False
    assert chat_deps.owner_has_conversation(db, owner, conversation + 1000) is False
    assert db.in_transaction() is False


# ---------- transaction lifecycle across the real boundaries ----------


def _lifecycle_app(points):
    """A throwaway route that registers and runs the REAL C9 pipeline on the request session.

    Fixture-free on purpose: the recorded values are ``db.in_transaction()`` at each boundary
    of the request-scoped session that all the dependencies share.
    """
    app = FastAPI()

    def auth_probe(
        credentials: HTTPAuthorizationCredentials = Depends(bearer_scheme),  # noqa: B008
        db=Depends(get_db),  # noqa: B008
    ):
        user = get_current_user(credentials, db)
        points["after_authentication"] = db.in_transaction()
        return user

    app.dependency_overrides[get_current_user] = auth_probe

    @app.post("/ask")
    def endpoint(
        db=Depends(get_db),  # noqa: B008
        ctx=Depends(chat_deps.owned_ask),  # noqa: B008
        key=Depends(chat_deps.request_idempotency_key),  # noqa: B008
        settings=Depends(chat_deps.ready_settings),  # noqa: B008
        provider=Depends(chat_deps.chat_provider),  # noqa: B008
        embedder=Depends(chat_deps.chat_embedder),  # noqa: B008
    ):
        points["before_registration"] = db.in_transaction()
        registered = register_request(
            db,
            ctx.owner_id,
            key,
            canonical_request_sha256("ask", ctx.conversation_id, ctx.question, {}),
            conversation_id=ctx.conversation_id,
        )
        points["after_registration"] = db.in_transaction()
        refused = map_registration_outcome(registered.outcome)
        assert refused is None and registered.outcome is RegistrationOutcome.CREATED
        points["before_pipeline"] = db.in_transaction()
        result = run_chat_pipeline(
            db,
            owner_id=ctx.owner_id,
            request_id=registered.request_id,
            question=ctx.question,
            provider=provider,
            settings=settings,
            embedder=embedder,
        )
        points["after_pipeline"] = db.in_transaction()
        mapping = map_pipeline_outcome(result.outcome, result.error_code)
        return {
            "outcome": result.outcome.value,
            "status": mapping.status_code,
            "no_answer": mapping.no_answer,
        }

    return app


def test_the_session_transaction_state_at_every_boundary(
    spies, monkeypatch, auth_headers
):
    points = {}
    real_hand_off = chat_deps.end_read_transaction
    real_has = chat_deps.owner_has_conversation
    real_get = chat_deps.get_conversation

    def hand_off(db):
        points["before_hand_off_1"] = db.in_transaction()
        real_hand_off(db)
        points["after_hand_off_1"] = db.in_transaction()

    def lookup(session, conversation_id, owner_id):
        points["inside_ownership_select"] = session.in_transaction()
        return real_get(session, conversation_id, owner_id)

    def has(db, owner_id, conversation_id):
        found = real_has(db, owner_id, conversation_id)
        points["after_hand_off_2"] = db.in_transaction()
        return found

    monkeypatch.setattr(chat_deps, "end_read_transaction", hand_off)
    monkeypatch.setattr(chat_deps, "get_conversation", lookup)
    monkeypatch.setattr(chat_deps, "owner_has_conversation", has)

    owner = user_id("alice@example.com")
    conversation = add_conversation(owner)
    api = TestClient(_lifecycle_app(points), raise_server_exceptions=False)
    response = api.post(
        "/ask",
        json={"question": "nothing indexed", "conversation_id": conversation},
        headers={**auth_headers, **KEY},
    )

    assert response.status_code == 200, response.text
    assert response.json() == {"outcome": "failed", "status": 200, "no_answer": True}
    assert points == {
        "after_authentication": True,
        "before_hand_off_1": True,
        "after_hand_off_1": False,
        "inside_ownership_select": True,
        "after_hand_off_2": False,
        "before_registration": False,
        "after_registration": False,
        "before_pipeline": False,
        "after_pipeline": False,
    }
    assert spies.providers[0].calls == []  # no_context ends before any provider call


def test_a_new_conversation_hands_off_the_session_without_an_ownership_select(
    spies, monkeypatch, auth_headers
):
    points = {}
    real_get = chat_deps.get_conversation
    monkeypatch.setattr(
        chat_deps,
        "get_conversation",
        lambda *a: points.setdefault("selected", True) and real_get(*a),
    )
    api = TestClient(_lifecycle_app(points), raise_server_exceptions=False)
    response = api.post(
        "/ask", json={"question": "nothing indexed"}, headers={**auth_headers, **KEY}
    )

    assert response.status_code == 200, response.text
    assert "selected" not in points
    assert points["after_authentication"] is True
    assert (
        points["before_registration"],
        points["after_registration"],
        points["before_pipeline"],
    ) == (
        False,
        False,
        False,
    )


def test_pending_work_on_the_request_session_fails_the_request_before_anything_is_built(
    spies, auth_headers
):
    app = FastAPI()

    def auth_with_pending_work(
        credentials: HTTPAuthorizationCredentials = Depends(bearer_scheme),  # noqa: B008
        db=Depends(get_db),  # noqa: B008
    ):
        user = get_current_user(credentials, db)
        db.add(Conversation(owner_id=user.id, title="unrelated pending work"))
        return user

    app.dependency_overrides[get_current_user] = auth_with_pending_work

    @app.post("/ask")
    def endpoint(
        ctx=Depends(chat_deps.owned_ask),  # noqa: B008
        provider=Depends(chat_deps.chat_provider),  # noqa: B008
    ):
        return {"ok": True}

    api = TestClient(app, raise_server_exceptions=False)
    response = api.post("/ask", json=GOOD, headers={**auth_headers, **KEY})

    assert response.status_code == 500
    assert spies.log == ["validate"]
    assert spies.providers == []
    # The pending row was never flushed or committed by the hand-off.
    assert execute("SELECT count(*) FROM conversations").scalar_one() == 0


# ---------- contextualizer (R5.3.4 Stage D) ----------
#
# No database: these tests also run with ``--noconftest``.

STEP_MODULE = "app.rag.chat_contextualization_step"


def enabled_settings(monkeypatch):
    """Enabled settings, which exist only while the activation lock is patched open."""
    monkeypatch.setattr(chat_config, "CONTEXTUALIZATION_ACTIVATION_APPROVED", True)
    return ChatSettings(
        groq_api_key=SecretStr("not-a-real-key"),
        daily_token_limit=1_000_000,
        model="m",
        contextualization_enabled=True,
    )


def test_a_disabled_contextualizer_is_none_and_the_step_is_not_imported(monkeypatch):
    # A None entry makes any import of the module raise.
    monkeypatch.setitem(sys.modules, STEP_MODULE, None)
    assert chat_deps.request_contextualizer(SETTINGS, FakeProvider()) is None


def test_the_disabled_path_never_loads_the_step_in_a_fresh_interpreter():
    program = f"""
import sys
from pydantic import SecretStr
from app.api import chat, chat_deps
from app.core.chat_config import ChatSettings

settings = ChatSettings(
    groq_api_key=SecretStr("not-a-real-key"), daily_token_limit=1_000_000, model="m"
)
print(chat_deps.request_contextualizer(settings, object()), {STEP_MODULE!r} in sys.modules)
"""
    done = subprocess.run(
        [sys.executable, "-c", program],
        cwd=Path(__file__).resolve().parents[1],
        env=os.environ.copy(),
        capture_output=True,
        text=True,
        check=True,
    )
    assert done.stdout.split() == ["None", "False"]


def test_an_enabled_contextualizer_is_the_step_on_the_given_provider(monkeypatch):
    settings = enabled_settings(monkeypatch)
    provider = FakeProvider()
    built = chat_deps.request_contextualizer(settings, provider)
    assert type(built) is ContextualizationStep
    assert built._provider is provider
    assert built._settings is settings


def test_the_activation_lock_is_closed_in_this_build():
    assert chat_config.CONTEXTUALIZATION_ACTIVATION_APPROVED is False
    with pytest.raises(ChatConfigError):
        ChatSettings(
            groq_api_key=SecretStr("not-a-real-key"),
            daily_token_limit=1_000_000,
            model="m",
            contextualization_enabled=True,
        )


def test_settings_forced_to_enabled_are_still_refused_by_the_step():
    forced = ChatSettings(
        groq_api_key=SecretStr("not-a-real-key"),
        daily_token_limit=1_000_000,
        model="m",
    )
    object.__setattr__(forced, "contextualization_enabled", True)
    with pytest.raises(ChatConfigError):
        chat_deps.request_contextualizer(forced, FakeProvider())


@pytest.fixture
def route(monkeypatch):
    """The real ask route; every earlier dependency and both services are replaced."""
    app = FastAPI()
    app.include_router(chat_api.router)
    state = SimpleNamespace(providers=[], calls=[], settings=SETTINGS)

    def make_provider(settings):
        provider = FakeProvider()
        state.providers.append(provider)
        return provider

    def pipeline(db, **kwargs):
        state.calls.append(kwargs)
        return PipelineResult(PipelineOutcome.IN_PROGRESS_ELSEWHERE)

    app.dependency_overrides = {
        chat_deps.owned_ask: lambda: chat_deps.AskContext(1, "q", None),
        chat_deps.request_idempotency_key: lambda: "key-1",
        chat_deps.ready_settings: lambda: state.settings,
        chat_deps.chat_embedder: FakeEmbedder,
        get_db: lambda: None,
    }
    monkeypatch.setattr(chat_deps, "create_chat_provider", make_provider)
    monkeypatch.setattr(
        chat_api,
        "register_request",
        lambda *a, **k: SimpleNamespace(
            outcome=RegistrationOutcome.IN_PROGRESS_REPLAY, request_id=7
        ),
    )
    monkeypatch.setattr(chat_api, "run_chat_pipeline", pipeline)
    monkeypatch.setattr(chat_api, "_record", lambda *a: None)
    monkeypatch.setattr(limiter, "enabled", False)
    state.client = TestClient(app)
    return state


def test_the_route_passes_no_contextualizer_while_disabled(route):
    response = route.client.post("/ask", json={"question": "q"})
    assert response.status_code == 409
    (call,) = route.calls
    assert call["contextualizer"] is None
    assert [call["provider"]] == route.providers
    assert [p.closed for p in route.providers] == [1]


def test_the_route_passes_the_step_built_on_the_generation_provider(route, monkeypatch):
    route.settings = enabled_settings(monkeypatch)
    response = route.client.post("/ask", json={"question": "q"})
    assert response.status_code == 409
    (call,) = route.calls
    (provider,) = route.providers  # one provider for both uses
    assert type(call["contextualizer"]) is ContextualizationStep
    assert call["contextualizer"]._provider is provider
    assert call["provider"] is provider
    assert provider.closed == 1


def test_the_route_passes_on_exactly_what_the_dependency_returns(route):
    marker = object()
    route.client.app.dependency_overrides[chat_deps.request_contextualizer] = lambda: (
        marker
    )
    route.client.post("/ask", json={"question": "q"})
    (call,) = route.calls
    assert call["contextualizer"] is marker
