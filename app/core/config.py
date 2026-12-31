"""Application settings loaded from environment variables via Pydantic v2."""

from functools import lru_cache
from pathlib import Path
from typing import Annotated
from urllib.parse import parse_qsl, urlencode, urlsplit, urlunsplit

from pydantic import Field, SecretStr, field_validator, model_validator
from pydantic_settings import BaseSettings, SettingsConfigDict

from app.core.constants import (
    EmbeddingProviderName,
    Environment,
    IngestionExecutionMode,
    LLMProviderName,
    LogFormat,
    StorageBackendName,
)


def normalize_postgres_url_for_asyncpg(raw_url: str) -> tuple[str, bool]:
    """Normalize postgres:// / postgresql:// URLs and strip asyncpg-incompatible SSL params."""
    raw = raw_url.strip()
    if raw.startswith("postgres://"):
        raw = "postgresql+asyncpg://" + raw[len("postgres://") :]
    elif raw.startswith("postgresql://"):
        raw = "postgresql+asyncpg://" + raw[len("postgresql://") :]

    if not raw.startswith(("postgresql+asyncpg://", "postgresql+psycopg://")):
        raise ValueError("database_url must use a PostgreSQL scheme")

    parts = urlsplit(raw)
    ssl_required = parts.hostname is not None and parts.hostname.lower().endswith(".neon.tech")
    kept_params: list[tuple[str, str]] = []
    for key, val in parse_qsl(parts.query, keep_blank_values=True):
        lowered = key.lower()
        if lowered in {"sslmode", "ssl"}:
            if val.strip().lower() not in {"disable", "false", "0", "allow"}:
                ssl_required = True
            continue
        if lowered == "channel_binding":
            continue
        kept_params.append((key, val))

    cleaned = urlunsplit(
        (parts.scheme, parts.netloc, parts.path, urlencode(kept_params), parts.fragment)
    )
    return cleaned, ssl_required


class Settings(BaseSettings):
    """Runtime configuration for VeriDoc API and shared services."""

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
        case_sensitive=False,
    )

    app_name: str = Field(default="VeriDoc", min_length=1, max_length=100)
    app_env: Environment = Field(default=Environment.DEVELOPMENT)
    app_debug: bool = Field(default=False)
    api_v1_prefix: str = Field(default="/api/v1")

    log_level: str = Field(default="INFO")
    log_format: LogFormat = Field(default=LogFormat.JSON)

    database_url: SecretStr = Field(
        default=SecretStr(
            "postgresql+asyncpg://veridoc:veridoc_dev_password@localhost:5434/veridoc"
        )
    )
    database_direct_url: SecretStr | None = Field(default=None)
    database_ssl_required: bool = Field(default=False)
    db_echo: bool = Field(default=False)
    db_pool_size: Annotated[int, Field(ge=1, le=100)] = 5
    db_max_overflow: Annotated[int, Field(ge=0, le=100)] = 10
    db_pool_recycle_seconds: Annotated[int, Field(ge=60, le=86400)] = 1800
    db_connect_timeout_seconds: Annotated[float, Field(gt=0.0, le=60.0)] = 5.0

    cors_origins: list[str] = Field(default_factory=lambda: ["http://localhost:8501"])
    cors_allow_methods: list[str] = Field(
        default_factory=lambda: ["GET", "POST", "DELETE", "OPTIONS"]
    )
    cors_allow_headers: list[str] = Field(
        default_factory=lambda: ["Content-Type", "X-API-Key", "Authorization", "X-Request-ID"]
    )

    auth_enabled: bool = Field(default=False)
    auth_api_keys: SecretStr | None = Field(default=None)

    rate_limit_enabled: bool = Field(default=False)
    rate_limit_requests_per_minute: Annotated[int, Field(ge=1, le=10000)] = 60
    rate_limit_upload_requests_per_minute: Annotated[int, Field(ge=1, le=1000)] = 10
    rate_limit_fail_open: bool = Field(default=True)
    audit_log_enabled: bool = Field(default=True)
    metrics_enabled: bool = Field(default=True)
    metrics_require_auth: bool = Field(default=False)

    storage_backend: StorageBackendName = Field(default=StorageBackendName.LOCAL)
    storage_dir: Path = Field(default=Path("storage"))
    s3_endpoint_url: str | None = Field(default=None)
    s3_bucket_name: str | None = Field(default=None)
    s3_access_key_id: SecretStr | None = Field(default=None)
    s3_secret_access_key: SecretStr | None = Field(default=None)
    s3_region: str = Field(default="auto")
    max_upload_size_mb: Annotated[int, Field(ge=1, le=200)] = 20
    max_pdf_pages: Annotated[int, Field(ge=1, le=5000)] = 500
    docx_max_uncompressed_bytes: Annotated[int, Field(ge=1024 * 1024, le=1024 * 1024 * 1024)] = (
        100 * 1024 * 1024
    )
    docx_max_compression_ratio: Annotated[int, Field(ge=1, le=1000)] = 100
    docx_max_archive_entries: Annotated[int, Field(ge=1, le=10000)] = 1000
    embedding_provider: EmbeddingProviderName = Field(default=EmbeddingProviderName.LOCAL)
    embedding_model_name: str = Field(default="BAAI/bge-small-en-v1.5", min_length=1)
    gemini_embedding_model: str = Field(default="gemini-embedding-001", min_length=1)
    embedding_dimension: Annotated[int, Field(ge=1)] = 384
    embedding_batch_size: Annotated[int, Field(ge=1, le=256)] = 32
    embedding_normalize: bool = Field(default=True)
    embedding_query_instruction: str = Field(
        default="Represent this sentence for searching relevant passages: "
    )
    embedding_device: str | None = Field(default=None)

    chunk_size_chars: Annotated[int, Field(ge=100, le=10000)] = 1000
    chunk_overlap_chars: Annotated[int, Field(ge=0, le=2000)] = 150

    nlp_enrichment_enabled: bool = Field(default=True)
    nlp_max_keyphrases: Annotated[int, Field(ge=1, le=50)] = 10
    nlp_max_entities: Annotated[int, Field(ge=1, le=500)] = 100
    nlp_summary_sentences: Annotated[int, Field(ge=1, le=10)] = 3

    redis_url: SecretStr = Field(default=SecretStr("redis://localhost:6379/0"))
    redis_connect_timeout_seconds: Annotated[float, Field(gt=0.0, le=30.0)] = 3.0
    ingestion_execution_mode: IngestionExecutionMode = Field(default=IngestionExecutionMode.ARQ)
    ingestion_in_process_concurrency: Annotated[int, Field(ge=1, le=8)] = 1
    ingestion_max_retries: Annotated[int, Field(ge=0, le=10)] = 2
    ingestion_retry_delay_seconds: Annotated[int, Field(ge=1, le=300)] = 5
    ingestion_stale_timeout_seconds: Annotated[int, Field(ge=30, le=86400)] = 600

    retrieval_top_k: Annotated[int, Field(ge=1, le=50)] = 5
    retrieval_candidate_k: Annotated[int, Field(ge=1, le=100)] = 20
    retrieval_rrf_k: Annotated[int, Field(ge=1, le=1000)] = 60
    pgvector_ef_search: Annotated[int, Field(ge=1, le=1000)] = 40
    cache_enabled: bool = Field(default=True)
    retrieval_cache_ttl_seconds: Annotated[int, Field(ge=1, le=86400)] = 300
    embedding_cache_ttl_seconds: Annotated[int, Field(ge=1, le=604800)] = 3600
    reranker_enabled: bool = Field(default=False)
    reranker_model_name: str = Field(
        default="cross-encoder/ms-marco-MiniLM-L-6-v2",
        min_length=1,
    )

    llm_provider: LLMProviderName = Field(default=LLMProviderName.GEMINI)
    gemini_api_key: SecretStr | None = Field(default=None)
    gemini_model: str = Field(default="gemini-2.5-flash", min_length=1)
    llm_temperature: Annotated[float, Field(ge=0.0, le=2.0)] = 0.0
    llm_max_output_tokens: Annotated[int, Field(ge=64, le=8192)] = 1024
    llm_timeout_seconds: Annotated[float, Field(gt=0.0, le=300.0)] = 30.0

    rag_context_token_budget: Annotated[int, Field(ge=256, le=32000)] = 3000
    rag_max_history_turns: Annotated[int, Field(ge=0, le=20)] = 4
    rag_history_token_budget: Annotated[int, Field(ge=0, le=8000)] = 600

    eval_default_dataset_version: str = Field(default="v1", min_length=1, max_length=32)
    eval_stale_timeout_seconds: Annotated[int, Field(ge=5, le=86400)] = 300
    eval_heartbeat_interval_seconds: Annotated[float, Field(gt=0.0, le=300.0)] = 60.0
    eval_faithfulness_enabled: bool = Field(default=False)

    @field_validator("auth_api_keys")
    @classmethod
    def normalize_auth_api_keys(cls, value: SecretStr | None) -> SecretStr | None:
        """Treat blank auth API key strings as unset."""
        if value is None:
            return None
        stripped = value.get_secret_value().strip()
        if not stripped:
            return None
        return SecretStr(stripped)

    def security_posture_warnings(self) -> list[str]:
        """Return non-fatal warnings when running production with relaxed security defaults."""
        warnings: list[str] = []
        if self.app_env == Environment.PRODUCTION:
            if self.app_debug:
                warnings.append("APP_DEBUG is enabled in production.")
            if not self.auth_enabled:
                warnings.append("AUTH_ENABLED is false in production; API endpoints are open.")
            elif self.auth_api_keys is None:
                warnings.append("AUTH_ENABLED is true but AUTH_API_KEYS is empty.")
            if not self.rate_limit_enabled:
                warnings.append("RATE_LIMIT_ENABLED is false in production.")
            if "*" in self.cors_origins:
                warnings.append("CORS_ORIGINS contains wildcard '*' in production.")
        return warnings

    @field_validator("gemini_api_key")
    @classmethod
    def normalize_gemini_api_key(cls, value: SecretStr | None) -> SecretStr | None:
        """Treat blank API key strings as unset so missing credentials fail clearly."""
        if value is None:
            return None
        stripped = value.get_secret_value().strip()
        if not stripped:
            return None
        return SecretStr(stripped)

    @field_validator("redis_url")
    @classmethod
    def validate_redis_url(cls, value: SecretStr) -> SecretStr:
        """Ensure configured Redis URL uses redis:// or rediss:// scheme."""
        raw = value.get_secret_value().strip()
        if not raw.startswith(("redis://", "rediss://")):
            raise ValueError("redis_url must use a redis:// or rediss:// scheme")
        return SecretStr(raw)

    @model_validator(mode="after")
    def validate_chunk_settings(self) -> "Settings":
        """Ensure chunk overlap is strictly smaller than chunk size."""
        if self.chunk_overlap_chars >= self.chunk_size_chars:
            raise ValueError("chunk_overlap_chars must be less than chunk_size_chars")
        return self

    @property
    def max_upload_size_bytes(self) -> int:
        """Maximum allowed upload payload size in bytes."""
        return self.max_upload_size_mb * 1024 * 1024

    @field_validator("api_v1_prefix")
    @classmethod
    def validate_api_prefix(cls, value: str) -> str:
        """Ensure API version prefix begins with '/' and has no trailing '/'."""
        stripped = value.strip()
        if not stripped.startswith("/"):
            raise ValueError("api_v1_prefix must start with '/'")
        return stripped.rstrip("/") or "/api/v1"

    @field_validator("log_level")
    @classmethod
    def validate_log_level(cls, value: str) -> str:
        """Normalize and validate standard Python logging level names."""
        normalized = value.strip().upper()
        allowed = {"DEBUG", "INFO", "WARNING", "ERROR", "CRITICAL"}
        if normalized not in allowed:
            raise ValueError(f"log_level must be one of {sorted(allowed)}")
        return normalized

    @model_validator(mode="before")
    @classmethod
    def capture_ssl_flag_from_raw_database_url(cls, data: object) -> object:
        """Capture sslmode/ssl=require or .neon.tech before field validation strips query params."""
        if not isinstance(data, dict):
            return data
        raw_db = data.get("database_url") or data.get("DATABASE_URL")
        if raw_db is not None and not data.get("database_ssl_required"):
            raw_str = (
                raw_db.get_secret_value() if isinstance(raw_db, SecretStr) else str(raw_db)
            )
            try:
                _cleaned, ssl_needed = normalize_postgres_url_for_asyncpg(raw_str)
            except ValueError:
                ssl_needed = False
            if ssl_needed:
                data = dict(data)
                data["database_ssl_required"] = True
        return data

    @field_validator("database_direct_url")
    @classmethod
    def normalize_database_direct_url(cls, value: SecretStr | None) -> SecretStr | None:
        """Normalize optional direct PostgreSQL URL for Alembic migrations."""
        if value is None:
            return None
        stripped = value.get_secret_value().strip()
        if not stripped:
            return None
        cleaned, _ssl_needed = normalize_postgres_url_for_asyncpg(stripped)
        return SecretStr(cleaned)

    @field_validator("database_url")
    @classmethod
    def validate_database_url(cls, value: SecretStr) -> SecretStr:
        """Ensure PostgreSQL URL and normalize Render/Neon-style schemes for asyncpg."""
        cleaned, _ssl_needed = normalize_postgres_url_for_asyncpg(value.get_secret_value())
        return SecretStr(cleaned)

    @property
    def active_embedding_model_name(self) -> str:
        """Return the model identifier for the configured embedding provider."""
        if self.embedding_provider == EmbeddingProviderName.GEMINI:
            return self.gemini_embedding_model
        return self.embedding_model_name

    @property
    def effective_database_ssl_required(self) -> bool:
        """True when TLS is explicitly enabled or implied by the configured database URL."""
        if self.database_ssl_required:
            return True
        try:
            _cleaned, ssl_needed = normalize_postgres_url_for_asyncpg(
                self.database_url.get_secret_value()
            )
            return ssl_needed
        except ValueError:
            return False

    @property
    def effective_migration_database_url(self) -> tuple[str, bool]:
        """Return (url, ssl_required) for Alembic, preferring DATABASE_DIRECT_URL when set."""
        source = (
            self.database_direct_url.get_secret_value()
            if self.database_direct_url is not None
            else self.database_url.get_secret_value()
        )
        cleaned, ssl_needed = normalize_postgres_url_for_asyncpg(source)
        return cleaned, (self.database_ssl_required or ssl_needed)

    @model_validator(mode="after")
    def detect_ssl_from_raw_database_env(self) -> "Settings":
        """Ensure Neon hosts always enable TLS even when query params were omitted."""
        if ".neon.tech" in self.database_url.get_secret_value().lower():
            self.database_ssl_required = True
        return self


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    """Return cached application settings instance."""
    return Settings()
