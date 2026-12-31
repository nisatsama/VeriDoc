"""Unit tests for durable in-process ingestion dispatcher and startup recovery."""

from __future__ import annotations

import asyncio
import uuid

import pytest
from app.services.ingestion_service import ExecutionOutcome, IngestionExecutionResult
from app.workers.in_process import InProcessIngestionDispatcher


class _StubProcessor:
    def __init__(self, outcomes: dict[uuid.UUID, list[ExecutionOutcome]]) -> None:
        self.outcomes = outcomes
        self.calls: list[tuple[uuid.UUID, uuid.UUID]] = []

    async def process_job(
        self,
        *,
        document_id: uuid.UUID,
        job_id: uuid.UUID,
    ) -> IngestionExecutionResult:
        self.calls.append((document_id, job_id))
        seq = self.outcomes.get(job_id, [ExecutionOutcome.COMPLETED])
        outcome = seq.pop(0) if len(seq) > 1 else seq[0]
        return IngestionExecutionResult(outcome=outcome, attempts=len(self.calls))


@pytest.mark.unit
async def test_in_process_dispatcher_deduplicates_and_executes_jobs() -> None:
    """Duplicate enqueue of the same (doc_id, job_id) runs once and shuts down cleanly."""
    doc_id = uuid.uuid4()
    job_id = uuid.uuid4()
    processor = _StubProcessor({job_id: [ExecutionOutcome.COMPLETED]})
    dispatcher = InProcessIngestionDispatcher(
        processor=processor,
        concurrency=1,
        retry_delay_seconds=0.05,
    )
    try:
        id1 = await dispatcher.enqueue_document_ingestion(doc_id, job_id)
        id2 = await dispatcher.enqueue_document_ingestion(doc_id, job_id)
        assert id1 == id2 == f"inproc:{job_id}"
        await dispatcher.drain_pending(timeout_seconds=3.0)
        assert processor.calls == [(doc_id, job_id)]
    finally:
        await dispatcher.stop()
    assert dispatcher.is_running is False


@pytest.mark.unit
async def test_in_process_dispatcher_retries_retryable_failures() -> None:
    """Jobs returning RETRY_SCHEDULED are re-queued after retry_delay_seconds."""
    doc_id = uuid.uuid4()
    job_id = uuid.uuid4()
    processor = _StubProcessor(
        {job_id: [ExecutionOutcome.RETRY_SCHEDULED, ExecutionOutcome.COMPLETED]}
    )
    dispatcher = InProcessIngestionDispatcher(
        processor=processor,
        concurrency=1,
        retry_delay_seconds=0.05,
    )
    try:
        await dispatcher.enqueue_document_ingestion(doc_id, job_id)
        for _ in range(40):
            if len(processor.calls) >= 2:
                break
            await asyncio.sleep(0.05)
        assert len(processor.calls) == 2
        assert processor.calls == [(doc_id, job_id), (doc_id, job_id)]
    finally:
        await dispatcher.stop()


@pytest.mark.unit
async def test_in_process_dispatcher_suppresses_duplicates_during_retry_and_sweeps() -> None:
    """Retry backoff suppresses duplicates and periodic recovery callback executes automatically."""
    doc_id = uuid.uuid4()
    job_id = uuid.uuid4()
    processor = _StubProcessor(
        {job_id: [ExecutionOutcome.RETRY_SCHEDULED, ExecutionOutcome.COMPLETED]}
    )
    sweep_count = 0

    async def _recover() -> tuple[int, int, int]:
        nonlocal sweep_count
        sweep_count += 1
        return (0, 0, 0)

    dispatcher = InProcessIngestionDispatcher(
        processor=processor,
        concurrency=1,
        retry_delay_seconds=0.15,
        recovery_callback=_recover,
        recovery_interval_seconds=0.12,
    )
    try:
        await dispatcher.enqueue_document_ingestion(doc_id, job_id)
        await asyncio.sleep(0.05)
        # Enqueue again while sleeping inside retry backoff — must stay deduplicated.
        await dispatcher.enqueue_document_ingestion(doc_id, job_id)
        for _ in range(40):
            if len(processor.calls) >= 2 and sweep_count >= 1:
                break
            await asyncio.sleep(0.05)
        assert len(processor.calls) == 2
        assert sweep_count >= 1
    finally:
        await dispatcher.stop()
