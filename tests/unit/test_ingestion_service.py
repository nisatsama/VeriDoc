"""Unit tests for ingestion pipeline, error sanitization, ARQ task, and queue rollback."""

from pathlib import Path
from typing import Any
from uuid import UUID, uuid4

import fitz
import numpy as np
import pytest
from app.core.config import Settings
from app.core.constants import Environment, ErrorCode, LogFormat
from app.core.exceptions import (
    CorruptedPDFError,
    EmbeddingError,
    EmptyPDFError,
    EncryptedPDFError,
    PDFParsingError,
)
from app.ingestion.chunker import StructureAwareChunker
from app.ingestion.embeddings import SentenceTransformerEmbedder
from app.ingestion.pdf_parser import PyMuPDFParser
from app.ingestion.pipeline import IngestionPipeline
from app.services.ingestion_service import (
    ExecutionOutcome,
    IngestionExecutionResult,
    classify_and_sanitize_error,
)
from app.workers.tasks import ingest_document_task
from arq import Retry


class _FakeEncoder:
    def encode(
        self,
        sentences: list[str],
        *,
        batch_size: int = 32,  # noqa: ARG002
        normalize_embeddings: bool = True,  # noqa: ARG002
        convert_to_numpy: bool = True,  # noqa: ARG002
        show_progress_bar: bool = False,  # noqa: ARG002
    ) -> Any:
        rows = []
        for idx, _ in enumerate(sentences):
            vec = np.zeros(384, dtype=np.float32)
            vec[idx % 384] = 1.0
            rows.append(vec)
        return np.vstack(rows)


class _StubIngestionService:
    def __init__(self, outcome: ExecutionOutcome) -> None:
        self._outcome = outcome

    async def process_job(
        self,
        *,
        document_id: UUID,  # noqa: ARG002
        job_id: UUID,  # noqa: ARG002
    ) -> IngestionExecutionResult:
        return IngestionExecutionResult(
            outcome=self._outcome,
            attempts=1,
            page_count=2,
            chunk_count=3,
        )


@pytest.mark.unit
def test_classify_and_sanitize_error_hides_paths_and_sets_retryability() -> None:
    """Error classification strips internal paths/secrets and flags deterministic errors."""
    msg, retryable = classify_and_sanitize_error(
        EncryptedPDFError("C:\\secret\\storage\\doc.pdf is locked")
    )
    assert retryable is False
    assert "C:\\" not in msg
    assert "storage" not in msg

    msg_empty, retryable_empty = classify_and_sanitize_error(EmptyPDFError("/app/storage/x.pdf"))
    assert retryable_empty is False
    assert "/app/storage" not in msg_empty

    msg_corrupt, retryable_corrupt = classify_and_sanitize_error(
        CorruptedPDFError("bad /var/data/a.pdf")
    )
    assert retryable_corrupt is False
    assert "/var/data" not in msg_corrupt

    msg_missing, retryable_missing = classify_and_sanitize_error(
        PDFParsingError("missing /app/storage/123.pdf", code=ErrorCode.PDF_FILE_NOT_FOUND)
    )
    assert retryable_missing is False
    assert "/app/storage" not in msg_missing

    msg_emb, retryable_emb = classify_and_sanitize_error(
        EmbeddingError("secret token leak postgresql://user:pass@host/db")
    )
    assert retryable_emb is True
    assert "postgresql://" not in msg_emb
    assert "secret" not in msg_emb


@pytest.mark.unit
def test_ingestion_pipeline_runs_parse_chunk_and_embed(tmp_path: Path) -> None:
    """IngestionPipeline connects PyMuPDFParser, chunker, and embedder end-to-end."""
    pdf_path = tmp_path / "sample.pdf"
    doc = fitz.open()
    page1 = doc.new_page()
    page1.insert_text((72, 72), "Employees receive 20 days of annual leave.")
    page2 = doc.new_page()
    page2.insert_text((72, 72), "Policy HR-2026-014 defines travel reimbursement limits.")
    doc.save(pdf_path)
    doc.close()

    pipeline = IngestionPipeline(
        parser=PyMuPDFParser(),
        chunker=StructureAwareChunker(chunk_size=500, chunk_overlap=50),
        embedder=SentenceTransformerEmbedder(model=_FakeEncoder()),
    )
    doc_id = uuid4()
    result = pipeline.run(pdf_path, document_id=doc_id)

    assert result.page_count == 2
    assert len(result.chunks) == 2
    assert len(result.embeddings) == 2
    assert result.chunks[0].page_number == 1
    assert result.chunks[1].page_number == 2
    assert all(len(vec) == 384 for vec in result.embeddings)
    assert all(chunk.document_id == doc_id for chunk in result.chunks)


@pytest.mark.unit
async def test_arq_ingest_task_raises_retry_when_scheduled() -> None:
    """ingest_document_task raises arq.Retry on RETRY_SCHEDULED and returns summary otherwise."""
    settings = Settings(
        _env_file=None,  # type: ignore[call-arg]
        app_env=Environment.TEST,
        log_format=LogFormat.JSON,
        ingestion_retry_delay_seconds=7,
    )

    retry_ctx = {
        "ingestion_service": _StubIngestionService(ExecutionOutcome.RETRY_SCHEDULED),
        "settings": settings,
    }
    with pytest.raises(Retry) as exc_info:
        await ingest_document_task(retry_ctx, str(uuid4()), str(uuid4()))
    assert exc_info.value.defer_score is not None

    ok_ctx = {
        "ingestion_service": _StubIngestionService(ExecutionOutcome.COMPLETED),
        "settings": settings,
    }
    summary = await ingest_document_task(ok_ctx, str(uuid4()), str(uuid4()))
    assert summary == {
        "outcome": "COMPLETED",
        "attempts": 1,
        "page_count": 2,
        "chunk_count": 3,
    }
