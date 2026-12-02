"""ARQ background task definitions for asynchronous document ingestion."""

import logging
from typing import Any
from uuid import UUID

from arq import Retry

from app.core.config import Settings
from app.services.ingestion_service import (
    ExecutionOutcome,
    IngestionQueueProtocol,
    IngestionService,
)

logger = logging.getLogger(__name__)


async def ingest_document_task(
    ctx: dict[str, Any],
    document_id: str,
    job_id: str,
) -> dict[str, Any]:
    """Process a queued document ingestion job inside the ARQ worker."""
    service: IngestionService = ctx["ingestion_service"]
    settings: Settings = ctx["settings"]

    doc_uuid = UUID(document_id)
    job_uuid = UUID(job_id)

    result = await service.process_job(document_id=doc_uuid, job_id=job_uuid)
    if result.outcome == ExecutionOutcome.RETRY_SCHEDULED:
        raise Retry(defer=settings.ingestion_retry_delay_seconds)

    return {
        "outcome": result.outcome.value,
        "attempts": result.attempts,
        "page_count": result.page_count,
        "chunk_count": result.chunk_count,
    }


async def recover_stale_jobs_task(ctx: dict[str, Any]) -> dict[str, int]:
    """Periodic task that requeues or terminates stale PROCESSING ingestion jobs."""
    service: IngestionService = ctx["ingestion_service"]
    queue: IngestionQueueProtocol | None = ctx.get("queue")
    requeued, failed = await service.recover_stale_jobs(queue=queue)
    if requeued or failed:
        logger.info(
            "Recovered stale ingestion jobs",
            extra={"requeued": requeued, "failed": failed},
        )
    return {"requeued": requeued, "failed": failed}
