"""Infrastructure health, liveness, readiness, and Prometheus metrics endpoints."""

from typing import Annotated

from fastapi import APIRouter, Depends, Header, Response, status
from fastapi.responses import PlainTextResponse

from app.api.dependencies import (
    get_app_settings,
    get_database_health_status,
    get_redis_health_status,
)
from app.core.auth import authenticate_request
from app.core.config import Settings
from app.core.exceptions import NotFoundError
from app.core.metrics import metrics
from app.schemas.health import HealthChecks, HealthResponse

router = APIRouter(tags=["health"])


@router.get(
    "/health",
    response_model=HealthResponse,
    summary="Check API, database, and Redis readiness",
)
async def health_check(
    response: Response,
    db_healthy: Annotated[bool, Depends(get_database_health_status)],
    redis_healthy: Annotated[bool, Depends(get_redis_health_status)],
) -> HealthResponse:
    """Return service readiness status for PostgreSQL and Redis."""
    db_status = "ok" if db_healthy else "error"
    redis_status = "ok" if redis_healthy else "error"

    if not db_healthy or not redis_healthy:
        response.status_code = status.HTTP_503_SERVICE_UNAVAILABLE
        return HealthResponse(
            status="degraded",
            checks=HealthChecks(database=db_status, redis=redis_status),
        )

    return HealthResponse(
        status="ok",
        checks=HealthChecks(database=db_status, redis=redis_status),
    )


@router.get(
    "/health/live",
    summary="Lightweight process liveness probe",
)
async def liveness_check() -> dict[str, str]:
    """Return 200 ok when the API process event loop is responsive."""
    return {"status": "ok"}


@router.get(
    "/health/ready",
    response_model=HealthResponse,
    summary="Explicit readiness probe for PostgreSQL and Redis",
)
async def readiness_check(
    response: Response,
    db_healthy: Annotated[bool, Depends(get_database_health_status)],
    redis_healthy: Annotated[bool, Depends(get_redis_health_status)],
) -> HealthResponse:
    """Alias for /health readiness semantics for orchestrator probes."""
    return await health_check(response=response, db_healthy=db_healthy, redis_healthy=redis_healthy)


@router.get(
    "/metrics",
    response_class=PlainTextResponse,
    summary="Expose Prometheus-compatible operational metrics",
)
async def prometheus_metrics(
    settings: Annotated[Settings, Depends(get_app_settings)],
    x_api_key: Annotated[str | None, Header(alias="X-API-Key")] = None,
    authorization: Annotated[str | None, Header(alias="Authorization")] = None,
) -> PlainTextResponse:
    """Render in-process metrics in Prometheus 0.0.4 text exposition format."""
    if not settings.metrics_enabled:
        raise NotFoundError("Metrics endpoint is disabled.")
    if settings.metrics_require_auth and settings.auth_enabled:
        authenticate_request(settings, x_api_key=x_api_key, authorization=authorization)
    return PlainTextResponse(
        content=metrics.render_prometheus(),
        media_type="text/plain; version=0.0.4; charset=utf-8",
    )
