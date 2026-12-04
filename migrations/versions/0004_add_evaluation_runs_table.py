"""Add evaluation_runs table for reproducible RAG evaluation persistence.

Revision ID: 0004_add_evaluation_runs_table
Revises: 0003_add_query_logs_table
Create Date: 2026-12-04 12:48:00
"""

from collections.abc import Sequence

import sqlalchemy as sa
from alembic import op
from sqlalchemy.dialects import postgresql

revision: str = "0004_add_evaluation_runs_table"
down_revision: str | None = "0003_add_query_logs_table"
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None


def upgrade() -> None:
    """Create evaluation_runs table with lifecycle constraints and indexes."""
    op.create_table(
        "evaluation_runs",
        sa.Column("id", postgresql.UUID(as_uuid=True), nullable=False),
        sa.Column("dataset_version", sa.String(length=32), nullable=False),
        sa.Column(
            "status",
            sa.String(length=24),
            server_default="RUNNING",
            nullable=False,
        ),
        sa.Column(
            "heartbeat_at",
            sa.DateTime(timezone=True),
            server_default=sa.text("now()"),
            nullable=False,
        ),
        sa.Column(
            "fixture_document_ids",
            postgresql.JSONB(astext_type=sa.Text()),
            server_default=sa.text("'[]'::jsonb"),
            nullable=False,
        ),
        sa.Column(
            "eval_query_log_ids",
            postgresql.JSONB(astext_type=sa.Text()),
            server_default=sa.text("'[]'::jsonb"),
            nullable=False,
        ),
        sa.Column(
            "config",
            postgresql.JSONB(astext_type=sa.Text()),
            server_default=sa.text("'{}'::jsonb"),
            nullable=False,
        ),
        sa.Column(
            "metrics",
            postgresql.JSONB(astext_type=sa.Text()),
            server_default=sa.text("'{}'::jsonb"),
            nullable=False,
        ),
        sa.Column(
            "sample_results",
            postgresql.JSONB(astext_type=sa.Text()),
            server_default=sa.text("'[]'::jsonb"),
            nullable=False,
        ),
        sa.Column("failure_summary", sa.Text(), nullable=True),
        sa.Column(
            "created_at",
            sa.DateTime(timezone=True),
            server_default=sa.text("now()"),
            nullable=False,
        ),
        sa.Column("completed_at", sa.DateTime(timezone=True), nullable=True),
        sa.CheckConstraint(
            "status IN ('RUNNING', 'COMPLETED', 'FAILED')",
            name="ck_evaluation_runs_status_valid",
        ),
        sa.PrimaryKeyConstraint("id", name="pk_evaluation_runs"),
    )
    op.create_index(
        "ix_evaluation_runs_created_at_desc",
        "evaluation_runs",
        [sa.literal_column("created_at DESC")],
        unique=False,
    )
    op.create_index(
        "ix_evaluation_runs_status_heartbeat_at",
        "evaluation_runs",
        ["status", "heartbeat_at"],
        unique=False,
    )
    op.create_index(
        "ix_evaluation_runs_dataset_version",
        "evaluation_runs",
        ["dataset_version"],
        unique=False,
    )


def downgrade() -> None:
    """Drop evaluation_runs table and its indexes."""
    op.drop_index("ix_evaluation_runs_dataset_version", table_name="evaluation_runs")
    op.drop_index("ix_evaluation_runs_status_heartbeat_at", table_name="evaluation_runs")
    op.drop_index("ix_evaluation_runs_created_at_desc", table_name="evaluation_runs")
    op.drop_table("evaluation_runs")
