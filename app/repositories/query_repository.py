"""Data access repository for operational query logs."""

from uuid import UUID

from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from app.db.models.query_log import QueryLog


class QueryRepository:
    """Encapsulates SQLAlchemy persistence operations for query_logs."""

    def __init__(self, session: AsyncSession) -> None:
        self._session = session

    async def create(self, query_log: QueryLog) -> QueryLog:
        """Persist a QueryLog entry and refresh database-generated fields."""
        self._session.add(query_log)
        await self._session.commit()
        await self._session.refresh(query_log)
        return query_log

    async def get_by_id(self, query_id: UUID) -> QueryLog | None:
        """Fetch a single QueryLog record by UUID."""
        stmt = select(QueryLog).where(QueryLog.id == query_id)
        result = await self._session.execute(stmt)
        return result.scalar_one_or_none()

    async def list_recent(self, *, limit: int = 20) -> list[QueryLog]:
        """Return recent query logs ordered newest first."""
        stmt = (
            select(QueryLog).order_by(QueryLog.created_at.desc(), QueryLog.id.desc()).limit(limit)
        )
        return list((await self._session.execute(stmt)).scalars().all())

    async def rollback(self) -> None:
        """Roll back the active session transaction."""
        await self._session.rollback()
