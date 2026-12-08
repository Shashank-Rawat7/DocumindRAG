import re

from pydantic import Field, SecretStr, field_validator
from pydantic_settings import BaseSettings, SettingsConfigDict

# The default chat model has one definition, in chat_config. That module imports nothing from
# here, so this import cannot be circular and does not run any chat validation.
from app.core.chat_config import DEFAULT_MODEL

_COMMIT_HASH = re.compile(r"[0-9a-f]{40}")


class Settings(BaseSettings):
    app_name: str = "DocuMind API"
    environment: str = "development"

    database_url: str
    secret_key: str = Field(min_length=32)
    algorithm: str = "HS256"
    access_token_expire_minutes: int = 60

    # File upload settings
    upload_dir: str = "uploads"
    max_upload_mb: int = 10
    allowed_extensions: list[str] = [".pdf", ".txt", ".md", ".docx"]

    # Embedding settings (C2.4). The model is loaded from the local Hugging Face
    # cache only, at this exact commit; nothing is downloaded at runtime.
    embedding_model_id: str = Field(default="intfloat/multilingual-e5-small", min_length=1)
    embedding_model_revision: str = "614241f622f53c4eeff9890bdc4f31cfecc418b3"
    # Inputs per forward pass. 1 was chosen from the C2.3d CPU benchmark
    # (within 10% of the best English and Hindi throughput, no padding waste).
    embedding_batch_size: int = Field(default=1, ge=1)
    # Indexing lease (C5). A worker that claims a document holds it for this long;
    # once it expires, another worker may take the document over. Builds are not
    # heart-beaten in V1, so this must exceed the slowest expected build.
    indexing_lease_minutes: int = Field(default=15, ge=1)
    # Load the embedding model in a background thread at start-up (app/rag/warmup.py).
    # Off by default: tests, CLIs and other environments keep the lazy load.
    embedding_warmup_enabled: bool = False

    # Chat settings (C9). All optional HERE so the application starts, and document upload and
    # indexing keep working, without Groq credentials; only live chat is refused. They are
    # validated for live chat by app/core/chat_config.py when a chat request needs them.
    # The daily limit is deliberately a string: as an int field pydantic would accept "010",
    # "+5" or "1.0" (and, in python mode, True), so chat_config applies the strict rule instead.
    groq_api_key: SecretStr | None = None
    chat_daily_token_limit: str | None = None
    chat_model: str | None = DEFAULT_MODEL
    chat_contextualization_enabled: str | None = None
    chat_answer_tags_enabled: str | None = None
    chat_general_answers_enabled: str | None = None
    chat_history_enabled: str | None = None
    chat_hybrid_answers_enabled: str | None = None

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8"
    )

    @field_validator("embedding_model_id")
    @classmethod
    def _model_id_is_exact(cls, value: str) -> str:
        if not value or value != value.strip():
            raise ValueError(
                "embedding_model_id must be non-empty and have no leading or trailing whitespace"
            )
        return value

    @field_validator("embedding_model_revision")
    @classmethod
    def _revision_is_commit_hash(cls, value: str) -> str:
        if not _COMMIT_HASH.fullmatch(value):
            raise ValueError("embedding_model_revision must be a 40-character lowercase hex commit hash")
        return value


def load_settings() -> Settings:
    """Build Settings from the current process environment and the .env file.

    The module-level ``settings`` below is built this way once, at import. Chat readiness calls
    this again, at request time, so that chat variables follow the same sources (the process
    environment overrides .env) and a fix takes effect on the next call without a restart.
    """
    return Settings()


settings = load_settings()
