"""Async SQLAlchemy engine, session factory, and database health check."""

import asyncio
import logging
import ssl
from collections.abc import AsyncGenerator
from typing import Any

from sqlalchemy import text
from sqlalchemy.exc import SQLAlchemyError
from sqlalchemy.ext.asyncio import (
    AsyncEngine,
    AsyncSession,
    async_sessionmaker,
    create_async_engine,
)

from app.core.config import Settings

logger = logging.getLogger(__name__)


def build_asyncpg_connect_args(
    *,
    timeout_seconds: float | None = None,
    ssl_required: bool = False,
) -> dict[str, Any]:
    """Build asyncpg connect_args with verified TLS context when required (e.g. Neon)."""
    args: dict[str, Any] = {}
    if timeout_seconds is not None:
        args["timeout"] = timeout_seconds
    if ssl_required:
        args["ssl"] = ssl.create_default_context()
    return args


def create_async_engine_from_settings(settings: Settings) -> AsyncEngine:
    """Create an async SQLAlchemy engine configured from application settings."""
    return create_async_engine(
        settings.database_url.get_secret_value(),
        echo=settings.db_echo,
        pool_size=settings.db_pool_size,
        max_overflow=settings.db_max_overflow,
        pool_recycle=settings.db_pool_recycle_seconds,
        pool_pre_ping=True,
        connect_args=build_asyncpg_connect_args(
            timeout_seconds=settings.db_connect_timeout_seconds,
            ssl_required=settings.effective_database_ssl_required,
        ),
    )


def create_session_factory(engine: AsyncEngine) -> async_sessionmaker[AsyncSession]:
    """Create an async session factory bound to the provided engine."""
    return async_sessionmaker(
        bind=engine,
        class_=AsyncSession,
        expire_on_commit=False,
        autoflush=False,
    )


async def get_db_session(
    session_factory: async_sessionmaker[AsyncSession],
) -> AsyncGenerator[AsyncSession, None]:
    """Yield an AsyncSession and ensure proper cleanup."""
    async with session_factory() as session:
        yield session


async def check_database_health(
    engine: AsyncEngine,
    *,
    timeout_seconds: float = 3.0,
) -> bool:
    """Return True if PostgreSQL responds to a lightweight SELECT 1 probe."""
    try:
        async with asyncio.timeout(timeout_seconds):
            async with engine.connect() as conn:
                await conn.execute(text("SELECT 1"))
        return True
    except (SQLAlchemyError, OSError, TimeoutError) as exc:
        logger.warning(
            "Database health check failed",
            extra={"error_type": type(exc).__name__},
        )
        return False
