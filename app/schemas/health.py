"""Schemas for service health and readiness responses."""

from typing import Literal

from pydantic import BaseModel


class HealthChecks(BaseModel):
    """Readiness status for downstream infrastructure dependencies."""

    database: Literal["ok", "error"]
    redis: Literal["ok", "error", "not_configured"]


class HealthResponse(BaseModel):
    """Top-level health check response payload."""

    status: Literal["ok", "degraded"]
    checks: HealthChecks
