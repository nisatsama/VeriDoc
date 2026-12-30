"""Add pg_trgm GIN index on document_chunks.content for exact-identifier search.

Revision ID: 0006_pg_trgm_chunk_content
Revises: 0005_document_metadata_nlp
Create Date: 2026-12-30 23:10:00
"""

from collections.abc import Sequence

from alembic import op

revision: str = "0006_pg_trgm_chunk_content"
down_revision: str | None = "0005_document_metadata_nlp"
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None


def upgrade() -> None:
    """Enable pg_trgm and create GIN trigram index on document_chunks.content."""
    op.execute("CREATE EXTENSION IF NOT EXISTS pg_trgm")
    op.create_index(
        "ix_document_chunks_content_trgm",
        "document_chunks",
        ["content"],
        unique=False,
        postgresql_using="gin",
        postgresql_ops={"content": "gin_trgm_ops"},
    )


def downgrade() -> None:
    """Drop trigram GIN index from document_chunks (leaves pg_trgm extension intact)."""
    op.drop_index("ix_document_chunks_content_trgm", table_name="document_chunks")
