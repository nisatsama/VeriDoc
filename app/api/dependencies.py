"""Shared FastAPI dependencies for configuration, database, and health checks."""

from collections.abc import AsyncGenerator
from typing import Annotated

from fastapi import Depends, Request
from sqlalchemy.ext.asyncio import AsyncEngine, AsyncSession

from app.core.config import Settings, get_settings
from app.db.session import check_database_health
from app.repositories.document_repository import DocumentRepository
from app.services.document_service import DocumentService


def get_app_settings(request: Request) -> Settings:
    """Provide application settings attached to app state (or cached fallback)."""
    app_settings: Settings | None = getattr(request.app.state, "settings", None)
    return app_settings if app_settings is not None else get_settings()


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


def get_document_service(
    session: Annotated[AsyncSession, Depends(get_db)],
    settings: Annotated[Settings, Depends(get_app_settings)],
) -> DocumentService:
    """Construct a request-scoped DocumentService with repository and settings."""
    repository = DocumentRepository(session=session)
    return DocumentService(repository=repository, settings=settings)
