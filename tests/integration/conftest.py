"""Fixtures for PostgreSQL + pgvector integration tests."""

import os
from collections.abc import AsyncGenerator, Generator
from pathlib import Path
from urllib.parse import urlsplit
from uuid import UUID

import asyncpg
import pytest
from alembic import command
from alembic.config import Config
from app.api.dependencies import get_ingestion_queue, get_redis_health_status
from app.core.config import Settings
from app.core.constants import Environment, LLMProviderName, LogFormat
from app.main import create_app
from fastapi import FastAPI
from fastapi.testclient import TestClient
from sqlalchemy import text
from sqlalchemy.engine import make_url
from sqlalchemy.ext.asyncio import AsyncEngine, create_async_engine

DEFAULT_TEST_DB_URL = (
    "postgresql+asyncpg://veridoc:veridoc_dev_password@localhost:5434/veridoc_test"
)
DEFAULT_TEST_REDIS_URL = "redis://localhost:6379/15"
REQUIRED_TEST_DATABASE_NAME = "veridoc_test"
REQUIRED_TEST_REDIS_DB = "15"


def assert_isolated_test_database(database_url: str) -> str:
    """Abort immediately unless database_url targets the isolated veridoc_test database."""
    parsed = make_url(database_url)
    if parsed.database != REQUIRED_TEST_DATABASE_NAME:
        raise RuntimeError(
            "Refusing to run destructive integration fixtures against non-test database "
            f"{parsed.database!r}; expected {REQUIRED_TEST_DATABASE_NAME!r}."
        )
    return database_url


def assert_isolated_test_redis(redis_url: str) -> str:
    """Abort immediately unless redis_url targets isolated Redis database 15."""
    parsed = urlsplit(redis_url.strip())
    if parsed.scheme not in ("redis", "rediss"):
        raise RuntimeError(f"Invalid test Redis URL scheme: {parsed.scheme!r}.")
    db_segment = parsed.path.lstrip("/").split("/", 1)[0]
    if db_segment != REQUIRED_TEST_REDIS_DB:
        raise RuntimeError(
            "Refusing to run destructive Redis operations against non-test Redis DB "
            f"{db_segment!r}; expected {REQUIRED_TEST_REDIS_DB!r}."
        )
    return redis_url


def get_test_database_url() -> str:
    """Resolve and validate isolated integration-test database URL."""
    return assert_isolated_test_database(
        os.getenv("VERIDOC_TEST_DATABASE_URL", DEFAULT_TEST_DB_URL)
    )


def get_test_redis_url() -> str:
    """Resolve and validate isolated integration-test Redis URL."""
    return assert_isolated_test_redis(os.getenv("VERIDOC_TEST_REDIS_URL", DEFAULT_TEST_REDIS_URL))


def _alembic_config(database_url: str) -> Config:
    """Build an Alembic Config pointing at migrations/ and the test database."""
    repo_root = Path(__file__).resolve().parents[2]
    cfg = Config(str(repo_root / "alembic.ini"))
    cfg.set_main_option("script_location", str(repo_root / "migrations"))
    cfg.set_main_option("sqlalchemy.url", database_url)
    return cfg


async def _ensure_test_database_exists(database_url: str) -> None:
    """Create the isolated test database if it does not already exist."""
    assert_isolated_test_database(database_url)
    parsed = make_url(database_url)
    db_name = parsed.database
    if not db_name:
        raise ValueError("Test database URL must include a database name")

    admin_conn = await asyncpg.connect(
        user=parsed.username,
        password=parsed.password,
        host=parsed.host or "localhost",
        port=parsed.port or 5432,
        database="postgres",
        timeout=5.0,
    )
    try:
        exists = await admin_conn.fetchval(
            "SELECT 1 FROM pg_database WHERE datname = $1",
            db_name,
        )
        if not exists:
            safe_ident = db_name.replace('"', '""')
            await admin_conn.execute(f'CREATE DATABASE "{safe_ident}"')
    finally:
        await admin_conn.close()


@pytest.fixture(scope="session")
def integration_db_url() -> str:
    """Ensure the isolated integration database exists and is migrated to head."""
    import asyncio

    db_url = get_test_database_url()
    assert_isolated_test_database(db_url)
    asyncio.run(_ensure_test_database_exists(db_url))
    command.upgrade(_alembic_config(db_url), "head")
    return db_url


@pytest.fixture
async def db_engine(integration_db_url: str) -> AsyncGenerator[AsyncEngine, None]:
    """Provide a clean AsyncEngine and truncate tables after each integration test."""
    assert_isolated_test_database(integration_db_url)
    engine = create_async_engine(integration_db_url, pool_pre_ping=True)
    try:
        async with engine.begin() as conn:
            assert_isolated_test_database(integration_db_url)
            await conn.execute(
                text(
                    "TRUNCATE TABLE evaluation_runs, query_logs, ingestion_jobs, "
                    "document_chunks, documents CASCADE"
                )
            )
        yield engine
    finally:
        async with engine.begin() as conn:
            await conn.execute(
                text(
                    "TRUNCATE TABLE evaluation_runs, query_logs, ingestion_jobs, "
                    "document_chunks, documents CASCADE"
                )
            )
        await engine.dispose()


@pytest.fixture
def integration_settings(integration_db_url: str, tmp_path: Path) -> Settings:
    """Provide Settings wired to the test database and an isolated storage directory."""
    storage = tmp_path / "storage"
    storage.mkdir(parents=True, exist_ok=True)
    return Settings(
        _env_file=None,  # type: ignore[call-arg]
        app_name="VeriDoc-Integration",
        app_env=Environment.TEST,
        app_debug=False,
        log_level="INFO",
        log_format=LogFormat.JSON,
        database_url=integration_db_url,  # type: ignore[arg-type]
        storage_dir=storage,
        max_upload_size_mb=1,
        llm_provider=LLMProviderName.GEMINI,
        gemini_api_key=None,
    )


class FakeIngestionQueue:
    """In-memory ingestion queue stub for isolated Document API CRUD tests."""

    def __init__(self) -> None:
        self.enqueued: list[tuple[UUID, UUID]] = []

    async def enqueue_document_ingestion(
        self,
        document_id: UUID,
        job_id: UUID,
    ) -> str | None:
        self.enqueued.append((document_id, job_id))
        return f"ingest:{job_id}"


@pytest.fixture
def fake_queue() -> FakeIngestionQueue:
    """Provide an isolated FakeIngestionQueue per test."""
    return FakeIngestionQueue()


@pytest.fixture
def integration_app(
    integration_settings: Settings,
    db_engine: AsyncEngine,  # noqa: ARG001
    fake_queue: FakeIngestionQueue,
) -> FastAPI:
    """Create FastAPI app configured for isolated integration tests."""
    application = create_app(settings=integration_settings)

    async def _redis_ok() -> bool:
        return True

    application.dependency_overrides[get_redis_health_status] = _redis_ok
    application.dependency_overrides[get_ingestion_queue] = lambda: fake_queue
    return application


@pytest.fixture
def integration_client(integration_app: FastAPI) -> Generator[TestClient, None, None]:
    """Yield TestClient backed by PostgreSQL + pgvector."""
    with TestClient(integration_app, raise_server_exceptions=False) as client:
        yield client
