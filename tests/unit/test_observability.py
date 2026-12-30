"""Unit tests for Phase 7 observability: metrics, probes, route cardinality, and prod compose."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest
from app.api.dependencies import get_database_health_status, get_redis_health_status
from app.core.config import Settings
from app.core.metrics import MetricsRegistry, metrics
from app.main import create_app
from fastapi.testclient import TestClient
from pydantic import SecretStr


@pytest.mark.unit
def test_metrics_registry_renders_prometheus_counters_and_histograms() -> None:
    """MetricsRegistry formats counters and histograms cleanly in Prometheus 0.0.4 text."""
    reg = MetricsRegistry(latency_buckets=(0.1, 1.0))
    reg.inc(
        "veridoc_test_total",
        labels={"provider": 'gemini"test', "status": "ok"},
        amount=2,
        help_text="Test counter.",
    )
    reg.observe(
        "veridoc_test_seconds",
        0.05,
        labels={"route": "/health"},
        help_text="Test latency.",
    )
    reg.observe(
        "veridoc_test_seconds",
        0.5,
        labels={"route": "/health"},
    )
    rendered = reg.render_prometheus()
    assert "# HELP veridoc_test_total Test counter." in rendered
    assert "# TYPE veridoc_test_total counter" in rendered
    assert 'veridoc_test_total{provider="gemini\\"test",status="ok"} 2' in rendered
    assert "# TYPE veridoc_test_seconds histogram" in rendered
    assert 'veridoc_test_seconds_bucket{le="0.1",route="/health"} 1' in rendered
    assert 'veridoc_test_seconds_bucket{le="1",route="/health"} 2' in rendered
    assert 'veridoc_test_seconds_bucket{le="+Inf",route="/health"} 2' in rendered
    assert 'veridoc_test_seconds_count{route="/health"} 2' in rendered


@pytest.mark.unit
def test_health_live_ready_and_metrics_endpoints(
    test_settings: Settings,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify /health/live stays 200 when deps fail, /health/ready reflects deps, and /metrics."""

    async def _no_redis(_settings: Any) -> None:
        return None

    async def _fail() -> bool:
        return False

    monkeypatch.setattr("app.main.create_redis_pool", _no_redis)
    metrics.reset()

    app = create_app(settings=test_settings)
    app.dependency_overrides[get_database_health_status] = _fail
    app.dependency_overrides[get_redis_health_status] = _fail

    with TestClient(app, raise_server_exceptions=False) as client:
        live = client.get("/health/live")
        assert live.status_code == 200
        assert live.json() == {"status": "ok"}

        ready = client.get("/health/ready")
        assert ready.status_code == 503
        assert ready.json()["status"] == "degraded"

        # Confirm UUID paths do not leak into metric route labels.
        client.get("/api/v1/documents/not-a-valid-uuid")
        metrics_resp = client.get("/metrics")
        assert metrics_resp.status_code == 200
        assert "text/plain" in metrics_resp.headers["content-type"]
        body = metrics_resp.text
        assert "veridoc_http_requests_total" in body
        assert 'route="/health/live"' in body
        assert 'route="/health/ready"' in body
        assert "not-a-valid-uuid" not in body


@pytest.mark.unit
def test_metrics_endpoint_respects_disabled_and_auth_flags(
    test_settings: Settings,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Metrics endpoint returns 404 when disabled and 401 when auth is required."""

    async def _no_redis(_settings: Any) -> None:
        return None

    monkeypatch.setattr("app.main.create_redis_pool", _no_redis)

    disabled_app = create_app(settings=test_settings.model_copy(update={"metrics_enabled": False}))
    with TestClient(disabled_app, raise_server_exceptions=False) as client:
        assert client.get("/metrics").status_code == 404

    authed_app = create_app(
        settings=test_settings.model_copy(
            update={
                "metrics_enabled": True,
                "metrics_require_auth": True,
                "auth_enabled": True,
                "auth_api_keys": SecretStr("ops:ops-metrics-secret"),
            }
        )
    )
    with TestClient(authed_app, raise_server_exceptions=False) as client:
        assert client.get("/metrics").status_code == 401
        ok = client.get("/metrics", headers={"Authorization": "Bearer ops-metrics-secret"})
        assert ok.status_code == 200


@pytest.mark.unit
def test_prod_compose_overlay_exists_with_expected_hardening() -> None:
    """Verify docker-compose.prod.yml defines migrate, log rotation, and closed DB/Redis ports."""
    prod_path = Path(__file__).resolve().parents[2] / "docker-compose.prod.yml"
    assert prod_path.exists()
    text = prod_path.read_text(encoding="utf-8")
    assert "migrate:" in text
    assert "alembic" in text
    assert "APP_ENV: production" in text
    assert "ports: !reset []" in text
    assert "max-size:" in text
    assert "METRICS_REQUIRE_AUTH" in text
