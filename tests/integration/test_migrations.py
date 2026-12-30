"""Integration tests verifying Alembic migrations and PostgreSQL/pgvector schema."""

import pytest
from alembic import command
from sqlalchemy import text
from sqlalchemy.ext.asyncio import AsyncEngine

from tests.integration.conftest import _alembic_config


@pytest.mark.integration
async def test_pgvector_extension_and_core_tables_exist(db_engine: AsyncEngine) -> None:
    """Initial migration enables pgvector and creates expected tables and indexes."""
    async with db_engine.connect() as conn:
        ext = await conn.execute(text("SELECT extname FROM pg_extension WHERE extname = 'vector'"))
        assert ext.scalar_one_or_none() == "vector"

        tables_res = await conn.execute(
            text(
                """
                SELECT table_name
                FROM information_schema.tables
                WHERE table_schema = 'public'
                  AND table_name IN (
                      'documents',
                      'document_chunks',
                      'ingestion_jobs',
                      'query_logs',
                      'evaluation_runs'
                  )
                """
            )
        )
        tables = {row[0] for row in tables_res.fetchall()}
        assert tables == {
            "documents",
            "document_chunks",
            "ingestion_jobs",
            "query_logs",
            "evaluation_runs",
        }

        gin_res = await conn.execute(
            text(
                """
                SELECT indexname
                FROM pg_indexes
                WHERE tablename = 'document_chunks'
                  AND indexname = 'ix_document_chunks_search_vector'
                """
            )
        )
        assert gin_res.scalar_one_or_none() == "ix_document_chunks_search_vector"

        hnsw_res = await conn.execute(
            text(
                """
                SELECT indexdef
                FROM pg_indexes
                WHERE tablename = 'document_chunks'
                  AND indexname = 'ix_document_chunks_embedding_hnsw'
                """
            )
        )
        hnsw_def = hnsw_res.scalar_one_or_none()
        assert hnsw_def is not None
        assert "USING hnsw" in hnsw_def
        assert "vector_cosine_ops" in hnsw_def

        eval_idx_res = await conn.execute(
            text(
                """
                SELECT indexname
                FROM pg_indexes
                WHERE tablename = 'evaluation_runs'
                """
            )
        )
        eval_indexes = {row[0] for row in eval_idx_res.fetchall()}
        assert {
            "ix_evaluation_runs_created_at_desc",
            "ix_evaluation_runs_status_heartbeat_at",
            "ix_evaluation_runs_dataset_version",
        }.issubset(eval_indexes)

        doc_cols_res = await conn.execute(
            text(
                """
                SELECT column_name
                FROM information_schema.columns
                WHERE table_schema = 'public' AND table_name = 'documents'
                """
            )
        )
        doc_cols = {row[0] for row in doc_cols_res.fetchall()}
        assert {
            "owner_id",
            "source_format",
            "title",
            "author",
            "language",
            "category",
            "category_confidence",
            "summary",
            "keywords",
            "entities",
            "structure_metadata",
            "nlp_metadata",
        }.issubset(doc_cols)

        doc_idx_res = await conn.execute(
            text("SELECT indexname FROM pg_indexes WHERE tablename = 'documents'")
        )
        doc_indexes = {row[0] for row in doc_idx_res.fetchall()}
        assert {"ix_documents_owner_id", "ux_documents_owner_checksum"}.issubset(doc_indexes)

        chunk_cols_res = await conn.execute(
            text(
                """
                SELECT column_name
                FROM information_schema.columns
                WHERE table_schema = 'public' AND table_name = 'document_chunks'
                """
            )
        )
        chunk_cols = {row[0] for row in chunk_cols_res.fetchall()}
        assert {"section_title", "section_level"}.issubset(chunk_cols)

        trgm_res = await conn.execute(
            text(
                """
                SELECT indexdef
                FROM pg_indexes
                WHERE tablename = 'document_chunks'
                  AND indexname = 'ix_document_chunks_content_trgm'
                """
            )
        )
        trgm_def = trgm_res.scalar_one_or_none()
        assert trgm_def is not None
        assert "USING gin" in trgm_def
        assert "gin_trgm_ops" in trgm_def

        qlog_cols_res = await conn.execute(
            text(
                """
                SELECT column_name
                FROM information_schema.columns
                WHERE table_schema = 'public' AND table_name = 'query_logs'
                """
            )
        )
        qlog_cols = {row[0] for row in qlog_cols_res.fetchall()}
        assert {"conversation_id", "owner_id"}.issubset(qlog_cols)

        qlog_idx_res = await conn.execute(
            text(
                """
                SELECT indexname
                FROM pg_indexes
                WHERE tablename = 'query_logs'
                """
            )
        )
        qlog_indexes = {row[0] for row in qlog_idx_res.fetchall()}
        assert {
            "ix_query_logs_conversation_created_at",
            "ix_query_logs_owner_created_at",
        }.issubset(qlog_indexes)


@pytest.mark.integration
def test_alembic_downgrade_and_upgrade_round_trip(integration_db_url: str) -> None:
    """Alembic downgrade to 0001 and base, and upgrade back to head, execute cleanly."""
    cfg = _alembic_config(integration_db_url)
    command.downgrade(cfg, "0007_query_log_conversation_id")
    command.upgrade(cfg, "head")
    command.downgrade(cfg, "0006_pg_trgm_chunk_content")
    command.upgrade(cfg, "head")
    command.downgrade(cfg, "0005_document_metadata_nlp")
    command.upgrade(cfg, "head")
    command.downgrade(cfg, "0004_add_evaluation_runs_table")
    command.upgrade(cfg, "head")
    command.downgrade(cfg, "0002_chunk_embedding_hnsw")
    command.upgrade(cfg, "head")
    command.downgrade(cfg, "0001_initial_document_tables")
    command.upgrade(cfg, "head")
    command.downgrade(cfg, "base")
    command.upgrade(cfg, "head")
