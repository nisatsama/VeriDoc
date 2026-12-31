"""ARQ worker configuration and lifecycle hooks."""

import logging
from typing import Any

from arq import cron

from app.core.cache import RedisCacheBackend
from app.core.config import get_settings
from app.core.logging import configure_logging
from app.core.storage import build_storage_backend
from app.db.session import create_async_engine_from_settings, create_session_factory
from app.ingestion.pipeline import IngestionPipeline
from app.services.ingestion_service import IngestionService
from app.workers.queue import ArqIngestionQueue, build_redis_settings
from app.workers.tasks import ingest_document_task, recover_stale_jobs_task

logger = logging.getLogger(__name__)


async def startup(ctx: dict[str, Any]) -> None:
    """Initialize DB engine, ingestion pipeline, and service dependencies for worker."""
    settings = get_settings()
    configure_logging(log_level=settings.log_level, log_format=settings.log_format)

    engine = create_async_engine_from_settings(settings)
    session_factory = create_session_factory(engine)
    pipeline = IngestionPipeline.from_settings(settings)
    cache_backend = RedisCacheBackend(ctx["redis"]) if settings.cache_enabled else None
    storage_backend = build_storage_backend(settings)
    service = IngestionService(
        session_factory=session_factory,
        pipeline=pipeline,
        settings=settings,
        cache=cache_backend,
        storage=storage_backend,
    )

    ctx["settings"] = settings
    ctx["db_engine"] = engine
    ctx["ingestion_service"] = service
    ctx["queue"] = ArqIngestionQueue(ctx["redis"])

    logger.info(
        "ARQ worker startup complete",
        extra={"embedding_model": settings.embedding_model_name},
    )


async def shutdown(ctx: dict[str, Any]) -> None:
    """Cleanly dispose worker database connections on shutdown."""
    engine = ctx.get("db_engine")
    if engine is not None:
        await engine.dispose()
    logger.info("ARQ worker shutdown complete")


class WorkerSettings:
    """ARQ WorkerSettings entrypoint (`arq app.workers.worker.WorkerSettings`)."""

    functions = [ingest_document_task]
    cron_jobs = [
        cron(
            recover_stale_jobs_task,
            minute={0, 5, 10, 15, 20, 25, 30, 35, 40, 45, 50, 55},
        )
    ]
    on_startup = startup
    on_shutdown = shutdown
    redis_settings = build_redis_settings(get_settings())
    # Keep ARQ max_tries above INGESTION_MAX_RETRIES;
    # IngestionJobRepository enforces the authoritative retry cap.
    max_tries = 10
    job_timeout = 300
    keep_result = 3600
