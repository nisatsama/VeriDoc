"""Durable PostgreSQL-backed in-process ingestion dispatcher for single-container free tiers."""

from __future__ import annotations

import asyncio
import logging
from typing import Protocol
from uuid import UUID

from app.services.ingestion_service import ExecutionOutcome, IngestionExecutionResult

logger = logging.getLogger(__name__)


class JobProcessorProtocol(Protocol):
    """Minimal interface matching IngestionService.process_job."""

    async def process_job(
        self,
        *,
        document_id: UUID,
        job_id: UUID,
    ) -> IngestionExecutionResult:
        """Claim and execute a single ingestion job idempotently."""


class InProcessIngestionDispatcher:
    """Bounded, tracked asyncio queue backed by PostgreSQL ingestion_jobs state.

    Unlike bare `asyncio.create_task()`, this dispatcher:
    - Bounds concurrency (default 1) to stay safely inside 512 MB RAM limits.
    - Tracks in-flight/pending (document_id, job_id) pairs to avoid duplicate enqueues.
    - Re-queues retryable failures after `retry_delay_seconds`.
    - Tracks all worker and retry tasks so shutdown cancels and awaits them cleanly.
    - Relies on PostgreSQL row-level locking (`claim_job`) + startup recovery so restarts
      never permanently strand QUEUED or interrupted PROCESSING jobs.
    """

    def __init__(
        self,
        *,
        processor: JobProcessorProtocol,
        concurrency: int = 1,
        retry_delay_seconds: float = 5.0,
        max_queue_size: int = 128,
    ) -> None:
        if concurrency < 1:
            raise ValueError("concurrency must be >= 1")
        self._processor = processor
        self._concurrency = concurrency
        self._retry_delay_seconds = max(0.0, float(retry_delay_seconds))
        self._queue: asyncio.Queue[tuple[UUID, UUID]] = asyncio.Queue(maxsize=max_queue_size)
        self._tracked_keys: set[tuple[UUID, UUID]] = set()
        self._worker_tasks: list[asyncio.Task[None]] = []
        self._retry_tasks: set[asyncio.Task[None]] = set()
        self._started = False
        self._stopping = False

    @property
    def is_running(self) -> bool:
        """True while background worker loops are active."""
        return self._started and not self._stopping

    async def start(self) -> None:
        """Start bounded worker loop tasks (idempotent)."""
        if self._started:
            return
        self._stopping = False
        self._started = True
        self._worker_tasks = [
            asyncio.create_task(self._worker_loop(idx), name=f"veridoc-ingest-{idx}")
            for idx in range(self._concurrency)
        ]

    async def enqueue_document_ingestion(self, document_id: UUID, job_id: UUID) -> str | None:
        """Queue a job idempotently without spawning untracked background tasks."""
        if self._stopping:
            raise RuntimeError("In-process ingestion dispatcher is shutting down.")
        if not self._started:
            await self.start()

        key = (document_id, job_id)
        if key in self._tracked_keys:
            return f"inproc:{job_id}"
        self._tracked_keys.add(key)
        try:
            self._queue.put_nowait(key)
        except asyncio.QueueFull:
            self._tracked_keys.discard(key)
            raise
        return f"inproc:{job_id}"

    async def drain_pending(self, *, timeout_seconds: float = 10.0) -> None:
        """Wait for currently queued items to complete (primarily for tests)."""
        async with asyncio.timeout(timeout_seconds):
            await self._queue.join()

    async def stop(self) -> None:
        """Gracefully cancel worker and retry timer tasks and await completion."""
        self._stopping = True
        all_tasks: list[asyncio.Task[None]] = [*self._worker_tasks, *self._retry_tasks]
        for task in all_tasks:
            task.cancel()
        if all_tasks:
            await asyncio.gather(*all_tasks, return_exceptions=True)
        self._worker_tasks.clear()
        self._retry_tasks.clear()
        self._tracked_keys.clear()
        self._started = False

    def _schedule_retry(self, document_id: UUID, job_id: UUID) -> None:
        if self._stopping:
            return

        async def _delayed_requeue() -> None:
            try:
                await asyncio.sleep(self._retry_delay_seconds)
                if not self._stopping:
                    await self.enqueue_document_ingestion(document_id, job_id)
            except asyncio.CancelledError:
                return
            except Exception as exc:
                logger.warning(
                    "Failed to re-queue retryable in-process ingestion job",
                    extra={
                        "document_id": str(document_id),
                        "job_id": str(job_id),
                        "error_type": type(exc).__name__,
                    },
                )

        retry_task = asyncio.create_task(
            _delayed_requeue(),
            name=f"veridoc-retry-{job_id}",
        )
        self._retry_tasks.add(retry_task)
        retry_task.add_done_callback(self._retry_tasks.discard)

    async def _worker_loop(self, worker_idx: int) -> None:
        logger.info("Started in-process ingestion worker", extra={"worker_index": worker_idx})
        try:
            while True:
                document_id, job_id = await self._queue.get()
                key = (document_id, job_id)
                try:
                    result = await self._processor.process_job(
                        document_id=document_id,
                        job_id=job_id,
                    )
                    if result.outcome == ExecutionOutcome.RETRY_SCHEDULED:
                        self._tracked_keys.discard(key)
                        self._schedule_retry(document_id, job_id)
                except asyncio.CancelledError:
                    raise
                except Exception as exc:
                    logger.exception(
                        "Unexpected error inside in-process ingestion worker",
                        extra={
                            "document_id": str(document_id),
                            "job_id": str(job_id),
                            "error_type": type(exc).__name__,
                        },
                    )
                finally:
                    self._tracked_keys.discard(key)
                    self._queue.task_done()
        except asyncio.CancelledError:
            logger.info("Stopped in-process ingestion worker", extra={"worker_index": worker_idx})
            raise
