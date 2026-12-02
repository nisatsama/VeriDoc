"""Shared pytest fixtures for VeriDoc unit and integration tests."""

from collections.abc import Generator

import pytest
from app.core.config import Settings
from app.core.constants import Environment, LogFormat
from app.main import create_app
from fastapi import FastAPI
from fastapi.testclient import TestClient


@pytest.fixture
def test_settings() -> Settings:
    """Provide isolated test settings without reading external .env files."""
    return Settings(
        _env_file=None,  # type: ignore[call-arg]
        app_name="VeriDoc-Test",
        app_env=Environment.TEST,
        app_debug=False,
        log_level="INFO",
        log_format=LogFormat.JSON,
        database_url="postgresql+asyncpg://veridoc:test_pass@localhost:5432/veridoc_test",
    )


@pytest.fixture
def app(test_settings: Settings) -> FastAPI:
    """Create a FastAPI application instance configured for testing."""
    return create_app(settings=test_settings)


@pytest.fixture
def client(app: FastAPI) -> Generator[TestClient, None, None]:
    """Yield a synchronous TestClient with lifespan enabled."""
    with TestClient(app, raise_server_exceptions=False) as test_client:
        yield test_client
