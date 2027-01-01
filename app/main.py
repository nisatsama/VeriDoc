"""FastAPI application factory and lifespan management."""

import logging
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from app import __version__
from app.api.v1.health import router as health_router
from app.api.v1.router import api_router
from app.core.cache import RedisCacheBackend
from app.core.config import Settings, get_settings
from app.core.constants import IngestionExecutionMode
from app.core.exceptions import register_exception_handlers
from app.core.logging import configure_logging
from app.core.middleware import (
    RequestIDMiddleware,
    RequestMetricsMiddleware,
    SecurityHeadersMiddleware,
)
from app.core.storage import build_storage_backend
from app.db.session import create_async_engine_from_settings, create_session_factory
from app.ingestion.pipeline import IngestionPipeline
from app.services.ingestion_service import IngestionService
from app.workers.in_process import InProcessIngestionDispatcher
from app.workers.queue import create_redis_pool

logger = logging.getLogger(__name__)


@asynccontextmanager
async def lifespan(app: FastAPI) -> AsyncIterator[None]:
    """Initialize and cleanly tear down shared application resources."""
    settings: Settings = app.state.settings
    engine = create_async_engine_from_settings(settings)
    app.state.db_engine = engine
    app.state.db_session_factory = create_session_factory(engine)

    redis_pool = None
    try:
        redis_pool = await create_redis_pool(settings)
    except Exception as exc:
        logger.warning(
            "Redis pool initialization failed at startup",
            extra={"error_type": type(exc).__name__},
        )
    app.state.redis_pool = redis_pool
    app.state.storage_backend = build_storage_backend(settings)

    dispatcher: InProcessIngestionDispatcher | None = None
    if settings.ingestion_execution_mode == IngestionExecutionMode.IN_PROCESS:
        pipeline = IngestionPipeline.from_settings(settings)
        cache_backend = (
            RedisCacheBackend(redis_pool)
            if settings.cache_enabled and redis_pool is not None
            else None
        )
        ingestion_service = IngestionService(
            session_factory=app.state.db_session_factory,
            pipeline=pipeline,
            settings=settings,
            cache=cache_backend,
            storage=app.state.storage_backend,
        )
        dispatcher = InProcessIngestionDispatcher(
            processor=ingestion_service,
            concurrency=settings.ingestion_in_process_concurrency,
            retry_delay_seconds=float(settings.ingestion_retry_delay_seconds),
            recovery_callback=lambda: ingestion_service.recover_pending_jobs(queue=dispatcher),
            recovery_interval_seconds=60.0,
        )
        await dispatcher.start()
        app.state.in_process_dispatcher = dispatcher
        try:
            (
                stale_requeued,
                queued_resumed,
                stale_failed,
            ) = await ingestion_service.recover_pending_jobs(queue=dispatcher)
            logger.info(
                "In-process ingestion startup recovery complete",
                extra={
                    "stale_requeued": stale_requeued,
                    "queued_resumed": queued_resumed,
                    "stale_failed": stale_failed,
                },
            )
            from app.repositories.document_repository import DocumentRepository

            async with app.state.db_session_factory() as check_session:
                mismatch_count = await DocumentRepository(
                    check_session
                ).count_embedding_model_mismatches(
                    expected_provider=settings.embedding_provider.value,
                    expected_model=settings.active_embedding_model_name,
                )
            if mismatch_count > 0:
                logger.error(
                    "Embedding model mismatch detected across completed documents; "
                    "re-ingest mismatched documents to avoid mixing vector spaces.",
                    extra={
                        "mismatch_count": mismatch_count,
                        "expected_provider": settings.embedding_provider.value,
                        "expected_model": settings.active_embedding_model_name,
                    },
                )
        except Exception as exc:
            logger.warning(
                "In-process startup recovery skipped due to startup error",
                extra={"error_type": type(exc).__name__},
            )

    for warning_msg in settings.security_posture_warnings():
        logger.warning("Security posture warning: %s", warning_msg)

    logger.info(
        "Application startup complete",
        extra={
            "app_name": settings.app_name,
            "environment": settings.app_env.value,
            "ingestion_mode": settings.ingestion_execution_mode.value,
            "embedding_provider": settings.embedding_provider.value,
            "storage_backend": settings.storage_backend.value,
        },
    )
    try:
        yield
    finally:
        if dispatcher is not None:
            await dispatcher.stop()
        llm_provider = getattr(app.state, "llm_provider", None)
        if llm_provider is not None:
            aclose = getattr(llm_provider, "aclose", None)
            if callable(aclose):
                try:
                    await aclose()
                except Exception as exc:
                    logger.warning(
                        "Failed to close cached LLM provider during shutdown",
                        extra={"error_type": type(exc).__name__},
                    )
        if redis_pool is not None:
            await redis_pool.aclose()
        await engine.dispose()
        logger.info("Application shutdown complete")


def create_app(settings: Settings | None = None) -> FastAPI:
    """Create and configure the FastAPI application instance."""
    resolved_settings = settings or get_settings()
    configure_logging(
        log_level=resolved_settings.log_level,
        log_format=resolved_settings.log_format,
    )

    application = FastAPI(
        title=resolved_settings.app_name,
        version=__version__,
        debug=resolved_settings.app_debug,
        lifespan=lifespan,
    )
    application.state.settings = resolved_settings

    application.add_middleware(
        CORSMiddleware,
        allow_origins=resolved_settings.cors_origins,
        allow_credentials=False,
        allow_methods=resolved_settings.cors_allow_methods,
        allow_headers=resolved_settings.cors_allow_headers,
        expose_headers=["X-Request-ID"],
    )
    application.add_middleware(SecurityHeadersMiddleware)
    application.add_middleware(RequestMetricsMiddleware)
    application.add_middleware(RequestIDMiddleware)

    register_exception_handlers(application)
    application.include_router(health_router)
    application.include_router(api_router, prefix=resolved_settings.api_v1_prefix)

    return application


app = create_app()
