"""Infrastructure health check endpoint."""

from typing import Annotated

from fastapi import APIRouter, Depends, Response, status

from app.api.dependencies import get_database_health_status
from app.schemas.health import HealthChecks, HealthResponse

router = APIRouter(tags=["health"])


@router.get(
    "/health",
    response_model=HealthResponse,
    summary="Check API and database readiness",
)
async def health_check(
    response: Response,
    db_healthy: Annotated[bool, Depends(get_database_health_status)],
) -> HealthResponse:
    """Return service readiness status for PostgreSQL and Redis."""
    if not db_healthy:
        response.status_code = status.HTTP_503_SERVICE_UNAVAILABLE
        return HealthResponse(
            status="degraded",
            checks=HealthChecks(database="error", redis="not_configured"),
        )

    return HealthResponse(
        status="ok",
        checks=HealthChecks(database="ok", redis="not_configured"),
    )
