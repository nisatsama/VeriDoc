"""Unit tests for multi-format IngestionPipeline with NLP enrichment and section metadata."""

from pathlib import Path
from uuid import uuid4

import pytest
from app.ingestion.chunker import StructureAwareChunker
from app.ingestion.pipeline import IngestionPipeline
from app.ingestion.registry import build_default_parser_registry
from app.nlp.enrichment import NLPEnrichmentService
from docx import Document as DocxDocument


class _StubEmbedder:
    model_name = "stub-384"
    dimension = 384

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        return [[1.0] + [0.0] * 383 for _ in texts]

    def embed_query(self, query: str) -> list[float]:  # noqa: ARG002
        return [1.0] + [0.0] * 383


@pytest.mark.unit
def test_ingestion_pipeline_enriches_docx_and_propagates_section_metadata(tmp_path: Path) -> None:
    docx_path = tmp_path / "policy.docx"
    doc = DocxDocument()
    doc.core_properties.title = "Employee Leave Policy"
    doc.add_heading("Annual Leave", level=1)
    doc.add_paragraph(
        "Employees become eligible for 20 days of paid annual leave after 12 months. "
        "Please email hr@example.com for HR-2026-001 requests."
    )
    doc.save(str(docx_path))

    pipeline = IngestionPipeline(
        parser=build_default_parser_registry(),
        chunker=StructureAwareChunker(chunk_size=1000, chunk_overlap=150),
        embedder=_StubEmbedder(),
        enrichment_service=NLPEnrichmentService(),
    )
    result = pipeline.run(docx_path, document_id=uuid4())

    assert result.source_format == "docx"
    assert result.section_count == 1
    assert result.metadata is not None
    assert result.metadata.title == "Employee Leave Policy"
    assert result.chunks[0].section_title == "Annual Leave"
    assert result.chunks[0].section_level == 1
    assert len(result.embeddings) == len(result.chunks)
    assert result.enrichment is not None
    assert result.enrichment.language == "en"
    assert result.enrichment.category == "hr_policy"
    assert result.enrichment.summary is not None
    assert any(e.text == "HR-2026-001" for e in result.enrichment.entities)


@pytest.mark.unit
def test_ingestion_pipeline_works_with_txt_and_disabled_enrichment(tmp_path: Path) -> None:
    txt_path = tmp_path / "arch.txt"
    txt_path.write_text(
        "# System Overview\n\nFastAPI backend serves document search endpoints over PostgreSQL.",
        encoding="utf-8",
    )

    pipeline = IngestionPipeline(
        parser=build_default_parser_registry(),
        chunker=StructureAwareChunker(chunk_size=500, chunk_overlap=50),
        embedder=_StubEmbedder(),
        enrichment_service=None,
    )
    result = pipeline.run(txt_path, document_id=uuid4())

    assert result.source_format == "txt"
    assert result.enrichment is None
    assert result.chunks[0].section_title == "System Overview"
    assert result.chunks[0].section_level == 1
