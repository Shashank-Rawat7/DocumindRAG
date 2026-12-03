import os
import subprocess
import sys
from pathlib import Path

import pytest
from sqlalchemy import text
from sqlalchemy.engine import make_url
from sqlalchemy.exc import OperationalError

PROJECT_ROOT = Path(__file__).resolve().parent.parent

TEST_DATABASE_URL = os.environ.get(
    "TEST_DATABASE_URL",
    "postgresql://documind_user:documind_pass@localhost:5434/documind_test",
)

if not (make_url(TEST_DATABASE_URL).database or "").endswith("_test"):
    raise RuntimeError("Refusing to run tests: the test database name must end with '_test'.")

# These MUST be set before the first `import app...`: Settings() and the
# database engine are created at import time.
os.environ["DATABASE_URL"] = TEST_DATABASE_URL
os.environ["SECRET_KEY"] = "test-secret-key-for-pytest-only-0123456789"
os.environ["ENVIRONMENT"] = "test"
# Overrides a developer's .env: no test run may start loading the real model at app start-up.
os.environ["EMBEDDING_WARMUP_ENABLED"] = "false"

from fastapi.testclient import TestClient  # noqa: E402

from app.api import documents as documents_api  # noqa: E402
from app.core import storage  # noqa: E402
from app.core.database import SessionLocal, engine  # noqa: E402
from app.core.observability_config import _reset_recorder_cache  # noqa: E402
from app.core.rate_limit import limiter  # noqa: E402
from app.main import app  # noqa: E402


@pytest.fixture(scope="session", autouse=True)
def _database():
    expected_database = make_url(TEST_DATABASE_URL).database

    if not expected_database or not expected_database.endswith("_test"):
        raise RuntimeError(
            "Refusing to reset database: expected database must end with '_test'."
        )

    if engine.url.database != expected_database:
        raise RuntimeError(
            "Refusing to reset database: the application engine URL "
            "does not match TEST_DATABASE_URL."
        )

    try:
        with engine.begin() as conn:
            actual_database = conn.execute(
                text("SELECT current_database()")
            ).scalar_one()

            if actual_database != expected_database:
                raise RuntimeError(
                    f"Refusing to reset database '{actual_database}'; "
                    f"expected '{expected_database}'."
                )

            conn.execute(text("DROP SCHEMA public CASCADE"))
            conn.execute(text("CREATE SCHEMA public"))
    except OperationalError:
        pytest.exit(
            "Cannot reach the test database. Is Docker running, and did you create "
            "'documind_test'? (see the CREATE DATABASE command)",
            returncode=2,
        )

    subprocess.run(
        [sys.executable, "-m", "alembic", "upgrade", "head"],
        cwd=PROJECT_ROOT,
        check=True,
    )
    yield
    engine.dispose()


@pytest.fixture(autouse=True)
def _clean_tables():
    yield
    with engine.begin() as conn:
        conn.execute(text("TRUNCATE TABLE documents, users RESTART IDENTITY CASCADE"))


@pytest.fixture(autouse=True)
def _limiter_off():
    limiter.enabled = False
    yield
    limiter.reset()
    limiter.enabled = True


@pytest.fixture(autouse=True)
def _no_dotenv_for_fresh_settings(monkeypatch):
    # Chat readiness builds a fresh Settings() on each uncached call, which also reads the
    # developer's real .env. A tester's GROQ_API_KEY or CHAT_DAILY_TOKEN_LIMIT there would then
    # make "chat is not configured" tests pass or fail depending on the machine. The module-level
    # `settings` was built at import and is unaffected. A test that wants a .env file sets
    # env_file itself (its monkeypatch call runs after this fixture, so it wins).
    from app.core.config import Settings

    monkeypatch.setitem(Settings.model_config, "env_file", None)


@pytest.fixture(autouse=True)
def _observability_off(monkeypatch):
    # O1.3: /ask records to a JSONL file when OBSERVABILITY_JSONL_PATH is set. No test may write
    # to a real path picked up from the developer's environment, and the cached recorder must
    # not leak between tests. monkeypatch restores the original environment afterwards.
    monkeypatch.delenv("OBSERVABILITY_JSONL_PATH", raising=False)
    _reset_recorder_cache()
    yield
    _reset_recorder_cache()


@pytest.fixture(autouse=True)
def _upload_dir(tmp_path, monkeypatch):
    monkeypatch.setattr(storage, "UPLOAD_ROOT", tmp_path.resolve())


def _no_auto_indexing_hook(document_id: int) -> None:
    """Stand-in for the upload endpoint's indexing hook: does nothing at all."""


@pytest.fixture(autouse=True)
def _no_auto_indexing(monkeypatch):
    # Uploads must not queue or run indexing (which would load the real embedding
    # model) in tests. Only the endpoint's reference is replaced: the hook module
    # and the C5.1/C5.2 code are untouched, so their tests exercise the real code.
    # A test that wants the real hook sets the attribute back itself; its
    # monkeypatch call runs after this fixture, so it wins.
    # Strict on purpose (no raising=False): if the endpoint's import is renamed, every test
    # fails loudly instead of this fixture silently stopping to protect them.
    monkeypatch.setattr(documents_api, "index_after_extraction", _no_auto_indexing_hook)


@pytest.fixture
def client():
    with TestClient(app) as test_client:
        yield test_client


@pytest.fixture
def db():
    session = SessionLocal()
    try:
        yield session
    finally:
        session.close()


@pytest.fixture
def make_user(client):
    def _make_user(email="alice@example.com", password="password123"):
        response = client.post(
            "/api/v1/auth/register", json={"email": email, "password": password}
        )
        assert response.status_code == 201, response.text

        response = client.post(
            "/api/v1/auth/login", json={"email": email, "password": password}
        )
        assert response.status_code == 200, response.text

        return {"Authorization": f"Bearer {response.json()['access_token']}"}

    return _make_user


@pytest.fixture
def auth_headers(make_user):
    return make_user()