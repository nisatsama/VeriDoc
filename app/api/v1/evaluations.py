"""Read-only API v1 endpoints for inspecting persisted evaluation runs."""

from __future__ import annotations

from typing import Annotated
from uuid import UUID

from fastapi import APIRouter, Depends, Query

from app.api.dependencies import enforce_api_rate_limit, get_evaluation_repository
from app.core.exceptions import NotFoundError
from app.db.models.evaluation_run import EvaluationRun
from app.repositories.evaluation_repository import EvaluationRepository
from app.schemas.evaluation import (
    EvaluationRunDetailResponse,
    EvaluationRunListResponse,
    EvaluationRunSummaryResponse,
)

router = APIRouter(
    prefix="/evaluations",
    tags=["Evaluations"],
    dependencies=[Depends(enforce_api_rate_limit)],
)


def _to_summary(row: EvaluationRun) -> EvaluationRunSummaryResponse:
    return EvaluationRunSummaryResponse(
        run_id=row.id,
        dataset_version=row.dataset_version,
        status=row.status,
        heartbeat_at=row.heartbeat_at,
        created_at=row.created_at,
        completed_at=row.completed_at,
        config=row.config or {},
        metrics=row.metrics or {},
        failure_summary=row.failure_summary,
    )


@router.get("/results", response_model=EvaluationRunListResponse)
async def list_evaluation_results(
    repo: Annotated[EvaluationRepository, Depends(get_evaluation_repository)],
    dataset_version: str | None = Query(default=None, min_length=1, max_length=32),
    limit: int = Query(default=20, ge=1, le=100),
    offset: int = Query(default=0, ge=0),
) -> EvaluationRunListResponse:
    """List persisted evaluation runs ordered newest first."""
    rows, total = await repo.list_runs(
        dataset_version=dataset_version,
        limit=limit,
        offset=offset,
    )
    return EvaluationRunListResponse(
        items=[_to_summary(row) for row in rows],
        total=total,
        limit=limit,
        offset=offset,
    )


@router.get("/results/{run_id}", response_model=EvaluationRunDetailResponse)
async def get_evaluation_result(
    run_id: UUID,
    repo: Annotated[EvaluationRepository, Depends(get_evaluation_repository)],
) -> EvaluationRunDetailResponse:
    """Retrieve a single self-contained historical evaluation report by run ID."""
    row = await repo.get_by_id(run_id)
    if row is None:
        raise NotFoundError(f"Evaluation run '{run_id}' was not found.")
    return EvaluationRunDetailResponse(
        run_id=row.id,
        dataset_version=row.dataset_version,
        status=row.status,
        heartbeat_at=row.heartbeat_at,
        created_at=row.created_at,
        completed_at=row.completed_at,
        config=row.config or {},
        metrics=row.metrics or {},
        failure_summary=row.failure_summary,
        sample_results=row.sample_results or [],
    )
