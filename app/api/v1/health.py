"""Infrastructure health check endpoint."""

from typing import Annotated

from fastapi import APIRouter, Depends, Response, status

from app.api.dependencies import get_database_health_status, get_redis_health_status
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
