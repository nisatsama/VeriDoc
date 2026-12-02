"""Shared FastAPI dependencies for configuration, database, and health checks."""

from collections.abc import AsyncGenerator
from typing import Annotated

from arq.connections import ArqRedis
from fastapi import Depends, Request
from sqlalchemy.ext.asyncio import AsyncEngine, AsyncSession

from app.core.config import Settings, get_settings
from app.db.session import check_database_health
from app.repositories.document_repository import DocumentRepository
from app.services.document_service import DocumentService
from app.services.ingestion_service import IngestionQueueProtocol
from app.workers.queue import ArqIngestionQueue, check_redis_health


def get_app_settings(request: Request) -> Settings:
    """Provide application settings attached to app state (or cached fallback)."""
    app_settings: Settings | None = getattr(request.app.state, "settings", None)
    return app_settings if app_settings is not None else get_settings()


def get_db_engine(request: Request) -> AsyncEngine:
    """Retrieve the application-scoped AsyncEngine from FastAPI app state."""
    return request.app.state.db_engine  # type: ignore[no-any-return]


def get_redis_pool(request: Request) -> ArqRedis | None:
    """Retrieve the application-scoped ArqRedis pool from FastAPI app state."""
    return getattr(request.app.state, "redis_pool", None)


async def get_db(request: Request) -> AsyncGenerator[AsyncSession, None]:
    """Provide an async database session per request."""
    session_factory = request.app.state.db_session_factory
    async with session_factory() as session:
        yield session


async def get_database_health_status(
    engine: Annotated[AsyncEngine, Depends(get_db_engine)],
) -> bool:
    """Check whether PostgreSQL is reachable."""
    return await check_database_health(engine)


async def get_redis_health_status(
    redis_pool: Annotated[ArqRedis | None, Depends(get_redis_pool)],
    settings: Annotated[Settings, Depends(get_app_settings)],
) -> bool:
    """Check whether Redis is reachable."""
    return await check_redis_health(
        redis_pool,
        timeout_seconds=settings.redis_connect_timeout_seconds,
    )


def get_ingestion_queue(
    redis_pool: Annotated[ArqRedis | None, Depends(get_redis_pool)],
) -> IngestionQueueProtocol | None:
    """Provide an ArqIngestionQueue when Redis is connected."""
    if redis_pool is None:
        return None
    return ArqIngestionQueue(redis_pool)


def get_document_service(
    session: Annotated[AsyncSession, Depends(get_db)],
    settings: Annotated[Settings, Depends(get_app_settings)],
    queue: Annotated[IngestionQueueProtocol | None, Depends(get_ingestion_queue)],
) -> DocumentService:
    """Construct a request-scoped DocumentService with repository, settings, and queue."""
    repository = DocumentRepository(session=session)
    return DocumentService(repository=repository, settings=settings, queue=queue)
