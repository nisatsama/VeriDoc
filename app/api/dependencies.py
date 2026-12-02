"""Shared FastAPI dependencies for configuration, database, and health checks."""

from collections.abc import AsyncGenerator
from typing import Annotated

from fastapi import Depends, Request
from sqlalchemy.ext.asyncio import AsyncEngine, AsyncSession

from app.core.config import Settings, get_settings
from app.db.session import check_database_health


def get_app_settings() -> Settings:
    """Provide cached application settings."""
    return get_settings()


def get_db_engine(request: Request) -> AsyncEngine:
    """Retrieve the application-scoped AsyncEngine from FastAPI app state."""
    return request.app.state.db_engine  # type: ignore[no-any-return]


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
