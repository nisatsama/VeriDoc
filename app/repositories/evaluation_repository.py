"""SQLAlchemy repository for crash-safe evaluation run persistence and stale recovery."""

from __future__ import annotations

from datetime import UTC, datetime, timedelta
from typing import Any
from uuid import UUID

from sqlalchemy import delete, func, select, update
from sqlalchemy.ext.asyncio import AsyncSession

from app.core.constants import EvaluationRunStatus
from app.db.models.document import Document
from app.db.models.evaluation_run import EvaluationRun
from app.db.models.query_log import QueryLog


class EvaluationRepository:
    """Data access layer for evaluation_runs, owned artifact tracking, and stale reconciliation."""

    def __init__(self, session: AsyncSession) -> None:
        self._session = session

    async def create_run(self, run: EvaluationRun) -> EvaluationRun:
        """Persist a new EvaluationRun row and return refreshed state."""
        self._session.add(run)
        await self._session.commit()
        await self._session.refresh(run)
        return run

    async def get_by_id(self, run_id: UUID) -> EvaluationRun | None:
        """Fetch an evaluation run by UUID primary key."""
        stmt = select(EvaluationRun).where(EvaluationRun.id == run_id)
        return await self._session.scalar(stmt)

    async def list_runs(
        self,
        *,
        dataset_version: str | None = None,
        limit: int = 20,
        offset: int = 0,
    ) -> tuple[list[EvaluationRun], int]:
        """List historical evaluation runs ordered newest first with total count."""
        base_filter = []
        if dataset_version is not None:
            base_filter.append(EvaluationRun.dataset_version == dataset_version)

        count_stmt = select(func.count(EvaluationRun.id)).where(*base_filter)
        total = int((await self._session.scalar(count_stmt)) or 0)

        items_stmt = (
            select(EvaluationRun)
            .where(*base_filter)
            .order_by(EvaluationRun.created_at.desc(), EvaluationRun.id.desc())
            .limit(limit)
            .offset(offset)
        )
        rows = list((await self._session.scalars(items_stmt)).all())
        return rows, total

    async def register_fixture_document(self, run_id: UUID, document_id: UUID) -> bool:
        """Atomically register an owned fixture document UUID prior to fixture ingestion."""
        stmt = (
            select(EvaluationRun)
            .where(
                EvaluationRun.id == run_id,
                EvaluationRun.status == EvaluationRunStatus.RUNNING.value,
            )
            .with_for_update()
        )
        run = await self._session.scalar(stmt)
        if run is None:
            await self._session.rollback()
            return False

        doc_str = str(document_id)
        existing = list(run.fixture_document_ids or [])
        if doc_str not in existing:
            existing.append(doc_str)
            run.fixture_document_ids = existing
        run.heartbeat_at = datetime.now(UTC)
        await self._session.commit()
        return True

    async def register_query_log(self, run_id: UUID, query_log_id: UUID) -> bool:
        """Atomically register an owned QueryLog UUID prior to executing generation."""
        stmt = (
            select(EvaluationRun)
            .where(
                EvaluationRun.id == run_id,
                EvaluationRun.status == EvaluationRunStatus.RUNNING.value,
            )
            .with_for_update()
        )
        run = await self._session.scalar(stmt)
        if run is None:
            await self._session.rollback()
            return False

        qlog_str = str(query_log_id)
        existing = list(run.eval_query_log_ids or [])
        if qlog_str not in existing:
            existing.append(qlog_str)
            run.eval_query_log_ids = existing
        run.heartbeat_at = datetime.now(UTC)
        await self._session.commit()
        return True

    async def append_sample_result_and_heartbeat(
        self,
        run_id: UUID,
        sample_result: dict[str, Any],
    ) -> bool:
        """Persist one completed/failed case outcome and refresh heartbeat_at."""
        stmt = (
            select(EvaluationRun)
            .where(
                EvaluationRun.id == run_id,
                EvaluationRun.status == EvaluationRunStatus.RUNNING.value,
            )
            .with_for_update()
        )
        run = await self._session.scalar(stmt)
        if run is None:
            await self._session.rollback()
            return False

        updated_samples = list(run.sample_results or [])
        updated_samples.append(sample_result)
        run.sample_results = updated_samples
        run.heartbeat_at = datetime.now(UTC)
        await self._session.commit()
        return True

    async def touch_heartbeat(
        self,
        run_id: UUID,
        *,
        now: datetime | None = None,
    ) -> bool:
        """Update heartbeat_at only if the run is still active RUNNING."""
        ts = now or datetime.now(UTC)
        stmt = (
            update(EvaluationRun)
            .where(
                EvaluationRun.id == run_id,
                EvaluationRun.status == EvaluationRunStatus.RUNNING.value,
            )
            .values(heartbeat_at=ts)
        )
        result = await self._session.execute(stmt)
        await self._session.commit()
        return int(result.rowcount or 0) > 0

    async def finalize_run(
        self,
        run_id: UUID,
        *,
        status: EvaluationRunStatus,
        metrics: dict[str, Any],
        failure_summary: str | None = None,
        completed_at: datetime | None = None,
    ) -> EvaluationRun | None:
        """Commit final metrics and transition a RUNNING evaluation run to COMPLETED or FAILED."""
        stmt = select(EvaluationRun).where(EvaluationRun.id == run_id).with_for_update()
        run = await self._session.scalar(stmt)
        if run is None:
            await self._session.rollback()
            return None

        ts = completed_at or datetime.now(UTC)
        run.status = status.value
        run.metrics = metrics
        run.failure_summary = failure_summary
        run.completed_at = ts
        run.heartbeat_at = ts
        await self._session.commit()
        await self._session.refresh(run)
        return run

    async def delete_run_owned_artifacts(self, run_id: UUID) -> tuple[int, int]:
        """Idempotently delete ONLY query_logs and documents owned by the specified run_id."""
        stmt = select(EvaluationRun).where(EvaluationRun.id == run_id)
        run = await self._session.scalar(stmt)
        if run is None:
            return (0, 0)

        deleted_qlogs = 0
        deleted_docs = 0

        qlog_uuids = self._parse_uuids(run.eval_query_log_ids or [])
        if qlog_uuids:
            q_res = await self._session.execute(delete(QueryLog).where(QueryLog.id.in_(qlog_uuids)))
            deleted_qlogs = int(q_res.rowcount or 0)

        doc_uuids = self._parse_uuids(run.fixture_document_ids or [])
        if doc_uuids:
            d_res = await self._session.execute(delete(Document).where(Document.id.in_(doc_uuids)))
            deleted_docs = int(d_res.rowcount or 0)

        await self._session.commit()
        return (deleted_qlogs, deleted_docs)

    async def reconcile_stale_running_runs(
        self,
        *,
        stale_timeout_seconds: int,
        now: datetime | None = None,
    ) -> list[UUID]:
        """Claim expired RUNNING evaluation runs with SKIP LOCKED, mark FAILED, and clean up.

        Concurrent runs that already transitioned to COMPLETED/FAILED or maintain active
        heartbeats newer than `(now - stale_timeout_seconds)` are untouched.
        """
        current_time = now or datetime.now(UTC)
        cutoff = current_time - timedelta(seconds=stale_timeout_seconds)

        stmt = (
            select(EvaluationRun)
            .where(
                EvaluationRun.status == EvaluationRunStatus.RUNNING.value,
                EvaluationRun.heartbeat_at < cutoff,
            )
            .order_by(EvaluationRun.heartbeat_at.asc())
            .with_for_update(skip_locked=True)
        )
        stale_runs = list((await self._session.scalars(stmt)).all())
        if not stale_runs:
            await self._session.rollback()
            return []

        reconciled_ids: list[UUID] = []
        qlog_uuids: list[UUID] = []
        doc_uuids: list[UUID] = []

        for run in stale_runs:
            run.status = EvaluationRunStatus.FAILED.value
            run.completed_at = current_time
            if not run.failure_summary:
                run.failure_summary = (
                    f"Marked FAILED by stale-run reconciliation after heartbeat exceeded "
                    f"{stale_timeout_seconds}s timeout."
                )
            reconciled_ids.append(run.id)
            qlog_uuids.extend(self._parse_uuids(run.eval_query_log_ids or []))
            doc_uuids.extend(self._parse_uuids(run.fixture_document_ids or []))

        if qlog_uuids:
            await self._session.execute(delete(QueryLog).where(QueryLog.id.in_(qlog_uuids)))
        if doc_uuids:
            await self._session.execute(delete(Document).where(Document.id.in_(doc_uuids)))

        await self._session.commit()
        return reconciled_ids

    @staticmethod
    def _parse_uuids(raw_values: list[str]) -> list[UUID]:
        parsed: list[UUID] = []
        for raw in raw_values:
            try:
                parsed.append(UUID(str(raw)))
            except ValueError:
                continue
        return parsed
