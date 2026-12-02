"""Add HNSW cosine similarity index on document_chunks.embedding.

Revision ID: 0002_chunk_embedding_hnsw
Revises: 0001_initial_document_tables
Create Date: 2026-12-02 21:05:00
"""

from collections.abc import Sequence

from alembic import op

revision: str = "0002_chunk_embedding_hnsw"
down_revision: str | None = "0001_initial_document_tables"
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None


def upgrade() -> None:
    """Create HNSW vector_cosine_ops index on document_chunks.embedding."""
    op.create_index(
        "ix_document_chunks_embedding_hnsw",
        "document_chunks",
        ["embedding"],
        unique=False,
        postgresql_using="hnsw",
        postgresql_with={"m": 16, "ef_construction": 64},
        postgresql_ops={"embedding": "vector_cosine_ops"},
    )


def downgrade() -> None:
    """Drop HNSW vector index from document_chunks."""
    op.drop_index("ix_document_chunks_embedding_hnsw", table_name="document_chunks")
