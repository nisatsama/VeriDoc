"""Unit tests for the /health endpoint, database, and Redis health checks."""

from contextlib import asynccontextmanager
from typing import Any

import pytest
from app.api.dependencies import get_database_health_status, get_redis_health_status
from app.db.session import check_database_health
from app.workers.queue import check_redis_health
from fastapi import FastAPI
from fastapi.testclient import TestClient
from redis.exceptions import RedisError
from sqlalchemy.exc import OperationalError


class _HealthyConnection:
    async def execute(self, _stmt: Any) -> None:
        return None


class _HealthyEngine:
    @asynccontextmanager
    async def connect(self) -> Any:
        yield _HealthyConnection()


class _FailingEngine:
    @asynccontextmanager
    async def connect(self) -> Any:
        raise OperationalError("SELECT 1", {}, Exception("connection refused"))
        yield  # pragma: no cover


class _HealthyRedis:
    async def ping(self) -> bool:
        return True


class _FailingRedis:
    async def ping(self) -> bool:
        raise RedisError("redis connection refused")


@pytest.mark.unit
def test_health_endpoint_returns_200_when_db_and_redis_ok(
    app: FastAPI,
    client: TestClient,
) -> None:
    """GET /health returns 200 and ok checks when PostgreSQL and Redis probes succeed."""

    async def _ok() -> bool:
        return True

    app.dependency_overrides[get_database_health_status] = _ok
    app.dependency_overrides[get_redis_health_status] = _ok
    try:
        response = client.get("/health")
    finally:
        app.dependency_overrides.clear()

    assert response.status_code == 200
    assert response.json() == {
        "status": "ok",
        "checks": {
            "database": "ok",
            "redis": "ok",
        },
    }


@pytest.mark.unit
def test_health_endpoint_returns_503_when_db_down(app: FastAPI, client: TestClient) -> None:
    """GET /health returns 503 degraded status when database probe fails."""

    async def _db_fail() -> bool:
        return False

    async def _redis_ok() -> bool:
        return True

    app.dependency_overrides[get_database_health_status] = _db_fail
    app.dependency_overrides[get_redis_health_status] = _redis_ok
    try:
        response = client.get("/health")
    finally:
        app.dependency_overrides.clear()

    assert response.status_code == 503
    assert response.json() == {
        "status": "degraded",
        "checks": {
            "database": "error",
            "redis": "ok",
        },
    }


@pytest.mark.unit
def test_health_endpoint_returns_503_when_redis_down(app: FastAPI, client: TestClient) -> None:
    """GET /health returns 503 degraded status when Redis probe fails."""

    async def _db_ok() -> bool:
        return True

    async def _redis_fail() -> bool:
        return False

    app.dependency_overrides[get_database_health_status] = _db_ok
    app.dependency_overrides[get_redis_health_status] = _redis_fail
    try:
        response = client.get("/health")
    finally:
        app.dependency_overrides.clear()

    assert response.status_code == 503
    assert response.json() == {
        "status": "degraded",
        "checks": {
            "database": "ok",
            "redis": "error",
        },
    }


@pytest.mark.unit
async def test_check_database_health_returns_true_on_success() -> None:
    """check_database_health returns True when SELECT 1 completes."""
    assert await check_database_health(_HealthyEngine()) is True  # type: ignore[arg-type]


@pytest.mark.unit
async def test_check_database_health_returns_false_on_sqlalchemy_error() -> None:
    """check_database_health catches database errors and returns False."""
    assert await check_database_health(_FailingEngine()) is False  # type: ignore[arg-type]


@pytest.mark.unit
async def test_check_redis_health_handles_ok_none_and_errors() -> None:
    """check_redis_health handles healthy pool, None pool, and RedisError cleanly."""
    assert await check_redis_health(_HealthyRedis()) is True  # type: ignore[arg-type]
    assert await check_redis_health(None) is False
    assert await check_redis_health(_FailingRedis()) is False  # type: ignore[arg-type]
