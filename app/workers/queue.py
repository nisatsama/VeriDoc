"""Redis pool management, ARQ queue enqueueing, and Redis readiness probe."""

import asyncio
import logging
from uuid import UUID

from arq import create_pool
from arq.connections import ArqRedis, RedisSettings
from redis.exceptions import RedisError

from app.core.config import Settings

logger = logging.getLogger(__name__)

INGEST_DOCUMENT_TASK_NAME = "ingest_document_task"


def build_redis_settings(settings: Settings) -> RedisSettings:
    """Create ARQ RedisSettings from application configuration."""
    return RedisSettings.from_dsn(settings.redis_url.get_secret_value())


async def create_redis_pool(settings: Settings) -> ArqRedis:
    """Create an ARQ Redis connection pool."""
    redis_settings = build_redis_settings(settings)
    redis_settings.conn_timeout = int(max(1, settings.redis_connect_timeout_seconds))
    return await create_pool(redis_settings)


async def check_redis_health(
    redis_pool: ArqRedis | None,
    *,
    timeout_seconds: float = 2.0,
) -> bool:
    """Return True if Redis responds to PING within timeout_seconds."""
    if redis_pool is None:
        return False
    try:
        async with asyncio.timeout(timeout_seconds):
            response = await redis_pool.ping()
        return bool(response)
    except (RedisError, OSError, TimeoutError) as exc:
        logger.warning(
            "Redis health check failed",
            extra={"error_type": type(exc).__name__},
        )
        return False


class ArqIngestionQueue:
    """Enqueue document ingestion jobs onto Redis via ARQ."""

    def __init__(self, redis_pool: ArqRedis) -> None:
        self._redis_pool = redis_pool

    async def enqueue_document_ingestion(
        self,
        document_id: UUID,
        job_id: UUID,
        *,
        dedup_key: str | None = None,
    ) -> str | None:
        """Push an ingestion task onto the ARQ queue with deterministic job ID."""
        arq_job_id = dedup_key or f"ingest:{job_id}"
        enqueued = await self._redis_pool.enqueue_job(
            INGEST_DOCUMENT_TASK_NAME,
            str(document_id),
            str(job_id),
            _job_id=arq_job_id,
        )
        return enqueued.job_id if enqueued is not None else None
