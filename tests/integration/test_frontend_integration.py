"""Integration tests wiring VeriDocAPIClient to live FastAPI + PostgreSQL backend."""

from __future__ import annotations

import uuid

import pytest
from app.api.dependencies import get_embedder, get_llm_provider
from app.core.constants import DocumentStatus
from app.db.models import Document
from app.db.models.evaluation_run import EvaluationRun
from app.ingestion.chunker import DocumentChunkData
from app.llm.providers.mock import MockLLMProvider
from app.repositories.chunk_repository import ChunkRepository
from fastapi import FastAPI
from fastapi.testclient import TestClient
from frontend.api_client import VeriDocAPIClient
from frontend.config import FrontendSettings
from frontend.models import ChatQueryRequestModel
from frontend.pages.documents import handle_pdf_upload
from sqlalchemy.ext.asyncio import AsyncEngine, AsyncSession, async_sessionmaker

SAMPLE_PDF = b"%PDF-1.4\n1 0 obj\n<< /Title (Frontend Integration Test) >>\nendobj\n%%EOF\n"


class _FrontendIntegrationEmbedder:
    """Fast deterministic 384-dim embedder matching seeded document chunks."""

    model_name = "frontend-integration-embedder"
    dimension = 384

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        return [self.embed_query(text) for text in texts]

    def embed_query(self, query: str) -> list[float]:
        vec = [0.0] * 384
        idx = 0 if "remote" in query.lower() else 1
        vec[idx] = 1.0
        return vec


@pytest.mark.integration
async def test_frontend_client_integrates_with_live_backend_endpoints(
    integration_app: FastAPI,
    integration_client: TestClient,
    db_engine: AsyncEngine,
) -> None:
    """Exercise VeriDocAPIClient across health, upload, list, status, chat, evals, and delete."""
    session_factory = async_sessionmaker(
        bind=db_engine,
        class_=AsyncSession,
        expire_on_commit=False,
    )

    ready_doc_id = uuid.uuid4()
    eval_run_id = uuid.uuid4()
    unit_vec = [1.0] + [0.0] * 383

    async with session_factory() as session:
        session.add(
            Document(
                id=ready_doc_id,
                filename="remote_work_policy.pdf",
                checksum="b" * 64,
                file_size=512,
                content_type="application/pdf",
                storage_path=f"{ready_doc_id}.pdf",
                status="COMPLETED",
                page_count=2,
            )
        )
        await session.commit()

        chunk_repo = ChunkRepository(session, embedding_dimension=384)
        chunks = await chunk_repo.replace_document_chunks(
            ready_doc_id,
            [
                DocumentChunkData(
                    chunk_index=0,
                    page_number=2,
                    content=(
                        "Employees may work remotely up to three days per week "
                        "with manager approval."
                    ),
                    token_count=14,
                )
            ],
            [unit_vec],
        )
        assert len(chunks) == 1

        session.add(
            EvaluationRun(
                id=eval_run_id,
                dataset_version="v1",
                status="COMPLETED",
                config={"provider": "mock", "model": "mock-v1"},
                metrics={"total_cases": 1, "completed_cases": 1, "failed_cases": 0},
                sample_results=[],
            )
        )
        await session.commit()

    integration_app.dependency_overrides[get_embedder] = lambda: _FrontendIntegrationEmbedder()
    integration_app.dependency_overrides[get_llm_provider] = lambda: MockLLMProvider()

    fe_client = VeriDocAPIClient(
        settings=FrontendSettings(
            _env_file=None,  # type: ignore[call-arg]
            backend_base_url="http://testserver",
        ),
        client=integration_client,
    )

    health = fe_client.check_health()
    assert health.status == "ok"

    uploaded = handle_pdf_upload(
        client=fe_client,
        filename="uploaded_handbook.pdf",
        content=SAMPLE_PDF,
    )
    assert uploaded.status == DocumentStatus.QUEUED

    listed = fe_client.list_all_documents()
    assert listed.total == 2

    status_resp = fe_client.get_document_status(uploaded.document_id)
    assert status_resp.document_status == DocumentStatus.QUEUED

    chat_resp = fe_client.query_documents(
        ChatQueryRequestModel(
            question="How many days per week can employees work remotely?",
            document_ids=[ready_doc_id],
            top_k=5,
        )
    )
    assert not chat_resp.abstained
    assert len(chat_resp.citations) == 1
    assert chat_resp.citations[0].filename == "remote_work_policy.pdf"

    abstain_resp = fe_client.query_documents(
        ChatQueryRequestModel(
            question="What is the underwater submarine fleet maintenance budget?",
            document_ids=[ready_doc_id],
            top_k=5,
        )
    )
    assert abstain_resp.abstained
    assert abstain_resp.citations == []

    eval_runs = fe_client.list_evaluation_runs(dataset_version="v1")
    assert eval_runs.total == 1
    assert eval_runs.items[0].run_id == eval_run_id

    fe_client.delete_document(uploaded.document_id)
    assert fe_client.list_all_documents().total == 1
