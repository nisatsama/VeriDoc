"""Unit tests for structure-aware chunking, overlap, and metadata preservation."""

import uuid

import pytest
from app.core.config import Settings
from app.ingestion.chunker import StructureAwareChunker
from app.ingestion.pdf_parser import ParsedDocument, ParsedPage
from pydantic import ValidationError


@pytest.mark.unit
def test_chunker_rejects_invalid_size_and_overlap() -> None:
    """Invalid chunk_size or chunk_overlap >= chunk_size raises ValueError."""
    with pytest.raises(ValueError):
        StructureAwareChunker(chunk_size=0, chunk_overlap=0)
    with pytest.raises(ValueError):
        StructureAwareChunker(chunk_size=200, chunk_overlap=-1)
    with pytest.raises(ValueError):
        StructureAwareChunker(chunk_size=200, chunk_overlap=200)


@pytest.mark.unit
def test_settings_rejects_chunk_overlap_ge_chunk_size() -> None:
    """Settings validates chunk_overlap_chars < chunk_size_chars."""
    with pytest.raises(ValidationError):
        Settings(
            _env_file=None,  # type: ignore[call-arg]
            chunk_size_chars=500,
            chunk_overlap_chars=500,
        )


@pytest.mark.unit
def test_chunker_preserves_page_boundaries_and_sequential_indices() -> None:
    """Chunks never cross page boundaries and maintain contiguous chunk_index."""
    doc_id = uuid.uuid4()
    parsed = ParsedDocument(
        page_count=2,
        pages=(
            ParsedPage(
                page_number=1,
                text="Section 1: Overview.\n\nEmployees receive 20 days of annual leave.",
            ),
            ParsedPage(
                page_number=2,
                text="Section 2: Policy ID HR-2026-014.\n\nReimbursements cap at 75,000.",
            ),
        ),
    )

    chunker = StructureAwareChunker(chunk_size=120, chunk_overlap=20)
    chunks = chunker.chunk_document(parsed, document_id=doc_id)

    assert len(chunks) == 2
    assert [c.chunk_index for c in chunks] == [0, 1]
    assert chunks[0].page_number == 1
    assert chunks[1].page_number == 2
    assert all(c.document_id == doc_id for c in chunks)
    assert all(c.token_count >= 1 for c in chunks)
    assert "HR-2026-014" in chunks[1].content


@pytest.mark.unit
def test_chunker_splits_oversized_paragraphs_and_applies_overlap() -> None:
    """Long multi-sentence paragraphs split along sentence boundaries with overlap."""
    sentences = [
        f"Sentence {i}: Employees must submit expense receipts within thirty days."
        for i in range(1, 10)
    ]
    parsed = ParsedDocument(
        page_count=1,
        pages=(ParsedPage(page_number=1, text=" ".join(sentences)),),
    )

    chunker = StructureAwareChunker(chunk_size=220, chunk_overlap=40)
    chunks = chunker.chunk_document(parsed)

    assert len(chunks) >= 3
    assert [c.chunk_index for c in chunks] == list(range(len(chunks)))
    assert all(c.page_number == 1 for c in chunks)
    assert all(1 <= len(c.content) <= 220 for c in chunks)

    # Second chunk should carry trailing overlap context from the first chunk.
    first_tail_word = chunks[0].content.split()[-1]
    assert first_tail_word in chunks[1].content


@pytest.mark.unit
def test_chunker_handles_single_unbroken_token_exceeding_chunk_size() -> None:
    """Ultra-long tokens without whitespace fall back cleanly to chunk_size slices."""
    long_token = "A" * 250
    parsed = ParsedDocument(
        page_count=1,
        pages=(ParsedPage(page_number=1, text=long_token),),
    )

    no_overlap_chunks = StructureAwareChunker(chunk_size=100, chunk_overlap=0).chunk_document(
        parsed
    )
    assert len(no_overlap_chunks) == 3
    assert [len(c.content) for c in no_overlap_chunks] == [100, 100, 50]
    assert "".join(c.content for c in no_overlap_chunks) == long_token

    overlapped_chunks = StructureAwareChunker(chunk_size=100, chunk_overlap=10).chunk_document(
        parsed
    )
    assert len(overlapped_chunks) == 3
    assert all(1 <= len(c.content) <= 100 for c in overlapped_chunks)
    assert [len(c.content) for c in overlapped_chunks] == [100, 100, 62]
    assert overlapped_chunks[2].content.endswith("A" * 50)
