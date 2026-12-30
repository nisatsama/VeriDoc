"""Add nullable owner_id columns and tenant-scoped checksum uniqueness.

Revision ID: 0008_owner_namespace_isolation
Revises: 0007_query_log_conversation_id
Create Date: 2026-12-30 23:55:00
"""

from collections.abc import Sequence

import sqlalchemy as sa
from alembic import op

revision: str = "0008_owner_namespace_isolation"
down_revision: str | None = "0007_query_log_conversation_id"
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None


def upgrade() -> None:
    """Add owner_id columns/indexes on documents and query_logs; scope checksum uniqueness."""
    op.add_column(
        "documents",
        sa.Column("owner_id", sa.String(length=64), nullable=True),
    )
    op.create_index("ix_documents_owner_id", "documents", ["owner_id"], unique=False)
    op.drop_index("ux_documents_checksum", table_name="documents")
    op.execute(
        "CREATE UNIQUE INDEX ux_documents_owner_checksum "
        "ON documents (COALESCE(owner_id, '__global__'), checksum)"
    )

    op.add_column(
        "query_logs",
        sa.Column("owner_id", sa.String(length=64), nullable=True),
    )
    op.create_index(
        "ix_query_logs_owner_created_at",
        "query_logs",
        ["owner_id", sa.literal_column("created_at DESC")],
        unique=False,
    )


def downgrade() -> None:
    """Revert owner_id columns/indexes and restore global checksum unique index."""
    op.drop_index("ix_query_logs_owner_created_at", table_name="query_logs")
    op.drop_column("query_logs", "owner_id")

    op.drop_index("ux_documents_owner_checksum", table_name="documents")
    op.create_index("ux_documents_checksum", "documents", ["checksum"], unique=True)
    op.drop_index("ix_documents_owner_id", table_name="documents")
    op.drop_column("documents", "owner_id")
