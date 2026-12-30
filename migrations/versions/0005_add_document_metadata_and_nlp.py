"""Add structured document metadata, NLP enrichment, and chunk section columns.

Revision ID: 0005_document_metadata_nlp
Revises: 0004_add_evaluation_runs_table
Create Date: 2026-12-30 22:50:00
"""

from collections.abc import Sequence

import sqlalchemy as sa
from alembic import op
from sqlalchemy.dialects import postgresql

revision: str = "0005_document_metadata_nlp"
down_revision: str | None = "0004_add_evaluation_runs_table"
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None


def upgrade() -> None:
    """Add optional metadata and NLP enrichment columns to documents and chunks."""
    op.add_column(
        "documents",
        sa.Column(
            "source_format",
            sa.String(length=16),
            server_default="pdf",
            nullable=False,
        ),
    )
    op.add_column("documents", sa.Column("title", sa.String(length=255), nullable=True))
    op.add_column("documents", sa.Column("author", sa.String(length=255), nullable=True))
    op.add_column("documents", sa.Column("language", sa.String(length=16), nullable=True))
    op.add_column("documents", sa.Column("category", sa.String(length=64), nullable=True))
    op.add_column("documents", sa.Column("category_confidence", sa.Float(), nullable=True))
    op.add_column("documents", sa.Column("summary", sa.Text(), nullable=True))
    op.add_column(
        "documents",
        sa.Column(
            "keywords",
            postgresql.JSONB(astext_type=sa.Text()),
            server_default=sa.text("'[]'::jsonb"),
            nullable=False,
        ),
    )
    op.add_column(
        "documents",
        sa.Column(
            "entities",
            postgresql.JSONB(astext_type=sa.Text()),
            server_default=sa.text("'[]'::jsonb"),
            nullable=False,
        ),
    )
    op.add_column(
        "documents",
        sa.Column(
            "structure_metadata",
            postgresql.JSONB(astext_type=sa.Text()),
            server_default=sa.text("'{}'::jsonb"),
            nullable=False,
        ),
    )
    op.add_column(
        "documents",
        sa.Column(
            "nlp_metadata",
            postgresql.JSONB(astext_type=sa.Text()),
            server_default=sa.text("'{}'::jsonb"),
            nullable=False,
        ),
    )
    op.create_check_constraint(
        "ck_documents_source_format_valid",
        "documents",
        "source_format IN ('pdf', 'docx', 'txt')",
    )
    op.create_index("ix_documents_category", "documents", ["category"], unique=False)
    op.create_index("ix_documents_source_format", "documents", ["source_format"], unique=False)

    op.add_column(
        "document_chunks",
        sa.Column("section_title", sa.String(length=255), nullable=True),
    )
    op.add_column(
        "document_chunks",
        sa.Column("section_level", sa.Integer(), nullable=True),
    )


def downgrade() -> None:
    """Remove Phase 2 metadata, NLP enrichment, and chunk section columns."""
    op.drop_column("document_chunks", "section_level")
    op.drop_column("document_chunks", "section_title")

    op.drop_index("ix_documents_source_format", table_name="documents")
    op.drop_index("ix_documents_category", table_name="documents")
    op.drop_constraint("ck_documents_source_format_valid", "documents", type_="check")
    op.drop_column("documents", "nlp_metadata")
    op.drop_column("documents", "structure_metadata")
    op.drop_column("documents", "entities")
    op.drop_column("documents", "keywords")
    op.drop_column("documents", "summary")
    op.drop_column("documents", "category_confidence")
    op.drop_column("documents", "category")
    op.drop_column("documents", "language")
    op.drop_column("documents", "author")
    op.drop_column("documents", "title")
    op.drop_column("documents", "source_format")
