"""Add nullable conversation_id column and index on query_logs for chat history.

Revision ID: 0007_query_log_conversation_id
Revises: 0006_pg_trgm_chunk_content
Create Date: 2026-12-30 23:30:00
"""

from collections.abc import Sequence

import sqlalchemy as sa
from alembic import op

revision: str = "0007_query_log_conversation_id"
down_revision: str | None = "0006_pg_trgm_chunk_content"
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None


def upgrade() -> None:
    """Add conversation_id column and descending timestamp index on query_logs."""
    op.add_column(
        "query_logs",
        sa.Column("conversation_id", sa.String(length=64), nullable=True),
    )
    op.create_index(
        "ix_query_logs_conversation_created_at",
        "query_logs",
        ["conversation_id", sa.literal_column("created_at DESC")],
        unique=False,
    )


def downgrade() -> None:
    """Drop conversation_id index and column from query_logs."""
    op.drop_index("ix_query_logs_conversation_created_at", table_name="query_logs")
    op.drop_column("query_logs", "conversation_id")
