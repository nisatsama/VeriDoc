"""Pydantic v2 response schemas for read-only evaluation results endpoints."""

from __future__ import annotations

from datetime import datetime
from typing import Any
from uuid import UUID

from pydantic import BaseModel, ConfigDict, Field


class EvaluationRunSummaryResponse(BaseModel):
    """Self-contained historical evaluation run summary."""

    model_config = ConfigDict(extra="forbid")

    run_id: UUID
    dataset_version: str
    status: str
    heartbeat_at: datetime
    created_at: datetime
    completed_at: datetime | None = None
    config: dict[str, Any] = Field(default_factory=dict)
    metrics: dict[str, Any] = Field(default_factory=dict)
    failure_summary: str | None = None


class EvaluationRunDetailResponse(EvaluationRunSummaryResponse):
    """Full self-contained evaluation report including per-case diagnostic samples."""

    sample_results: list[dict[str, Any]] = Field(default_factory=list)


class EvaluationRunListResponse(BaseModel):
    """Paginated list of persisted evaluation runs."""

    model_config = ConfigDict(extra="forbid")

    items: list[EvaluationRunSummaryResponse]
    total: int = Field(ge=0)
    limit: int = Field(ge=1)
    offset: int = Field(ge=0)
