"""Add query_logs table for operational RAG telemetry.

Revision ID: 0003_add_query_logs_table
Revises: 0002_chunk_embedding_hnsw
Create Date: 2026-12-02 22:58:00
"""

from collections.abc import Sequence

import sqlalchemy as sa
from alembic import op
from sqlalchemy.dialects import postgresql

revision: str = "0003_add_query_logs_table"
down_revision: str | None = "0002_chunk_embedding_hnsw"
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None


def upgrade() -> None:
    """Create query_logs table and supporting constraints/indexes."""
    op.create_table(
        "query_logs",
        sa.Column("id", postgresql.UUID(as_uuid=True), nullable=False),
        sa.Column("request_id", sa.String(length=64), nullable=False),
        sa.Column("question", sa.Text(), nullable=False),
        sa.Column(
            "document_ids",
            postgresql.JSONB(astext_type=sa.Text()),
            server_default=sa.text("'[]'::jsonb"),
            nullable=False,
        ),
        sa.Column(
            "retrieved_chunk_ids",
            postgresql.JSONB(astext_type=sa.Text()),
            server_default=sa.text("'[]'::jsonb"),
            nullable=False,
        ),
        sa.Column(
            "answer",
            sa.Text(),
            server_default=sa.text("''"),
            nullable=False,
        ),
        sa.Column(
            "abstained",
            sa.Boolean(),
            server_default=sa.text("false"),
            nullable=False,
        ),
        sa.Column(
            "citations",
            postgresql.JSONB(astext_type=sa.Text()),
            server_default=sa.text("'[]'::jsonb"),
            nullable=False,
        ),
        sa.Column(
            "invalid_citation_count",
            sa.Integer(),
            server_default=sa.text("0"),
            nullable=False,
        ),
        sa.Column("provider", sa.String(length=50), nullable=False),
        sa.Column("model", sa.String(length=100), nullable=False),
        sa.Column(
            "status",
            sa.String(length=32),
            server_default=sa.text("'SUCCEEDED'"),
            nullable=False,
        ),
        sa.Column("error_code", sa.String(length=64), nullable=True),
        sa.Column("latency_ms", sa.Integer(), nullable=False),
        sa.Column("token_usage", postgresql.JSONB(astext_type=sa.Text()), nullable=True),
        sa.Column(
            "created_at",
            sa.DateTime(timezone=True),
            server_default=sa.text("now()"),
            nullable=False,
        ),
        sa.CheckConstraint("latency_ms >= 0", name="ck_query_logs_latency_ms_non_negative"),
        sa.CheckConstraint(
            "invalid_citation_count >= 0",
            name="ck_query_logs_invalid_citation_count_non_negative",
        ),
        sa.CheckConstraint(
            "status IN ('SUCCEEDED', 'INSUFFICIENT_EVIDENCE', 'FAILED')",
            name="ck_query_logs_status_valid",
        ),
        sa.PrimaryKeyConstraint("id", name="pk_query_logs"),
    )
    op.create_index(
        "ix_query_logs_created_at",
        "query_logs",
        [sa.literal_column("created_at DESC")],
        unique=False,
    )
    op.create_index("ix_query_logs_request_id", "query_logs", ["request_id"], unique=False)


def downgrade() -> None:
    """Drop query_logs table and indexes."""
    op.drop_index("ix_query_logs_request_id", table_name="query_logs")
    op.drop_index("ix_query_logs_created_at", table_name="query_logs")
    op.drop_table("query_logs")
