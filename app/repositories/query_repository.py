"""Data access repository for operational query logs and conversation history."""

from uuid import UUID

from sqlalchemy import func, select
from sqlalchemy.ext.asyncio import AsyncSession

from app.core.constants import QueryLogStatus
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

    async def list_by_conversation(
        self,
        conversation_id: str,
        *,
        owner_id: str | None = None,
        limit: int = 6,
    ) -> list[QueryLog]:
        """Return recent non-failed turns for a conversation ordered oldest first."""
        stmt = select(QueryLog).where(
            QueryLog.conversation_id == conversation_id,
            QueryLog.status != QueryLogStatus.FAILED.value,
        )
        if owner_id is not None:
            stmt = stmt.where(QueryLog.owner_id == owner_id)
        stmt = stmt.order_by(QueryLog.created_at.desc(), QueryLog.id.desc()).limit(limit)
        rows = list((await self._session.execute(stmt)).scalars().all())
        rows.reverse()
        return rows

    async def list_history(
        self,
        *,
        conversation_id: str | None = None,
        owner_id: str | None = None,
        limit: int = 20,
        offset: int = 0,
    ) -> tuple[list[QueryLog], int]:
        """Return paginated query history (newest first) with total count."""
        filters = []
        if conversation_id is not None:
            filters.append(QueryLog.conversation_id == conversation_id)
        if owner_id is not None:
            filters.append(QueryLog.owner_id == owner_id)

        count_stmt = select(func.count(QueryLog.id)).where(*filters)
        total = int((await self._session.scalar(count_stmt)) or 0)

        items_stmt = (
            select(QueryLog)
            .where(*filters)
            .order_by(QueryLog.created_at.desc(), QueryLog.id.desc())
            .limit(limit)
            .offset(offset)
        )
        rows = list((await self._session.execute(items_stmt)).scalars().all())
        return rows, total

    async def rollback(self) -> None:
        """Roll back the active session transaction."""
        await self._session.rollback()
