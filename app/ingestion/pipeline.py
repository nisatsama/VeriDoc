"""End-to-end synchronous ingestion pipeline: parse -> chunk -> embed."""

from dataclasses import dataclass
from pathlib import Path
from uuid import UUID

from app.core.config import Settings
from app.ingestion.chunker import DocumentChunkData, StructureAwareChunker
from app.ingestion.embeddings import EmbeddingProvider, SentenceTransformerEmbedder
from app.ingestion.pdf_parser import PyMuPDFParser


@dataclass(frozen=True, slots=True)
class IngestionPipelineResult:
    """Output produced by parsing, chunking, and embedding a PDF document."""

    page_count: int
    chunks: list[DocumentChunkData]
    embeddings: list[list[float]]


class IngestionPipeline:
    """Coordinates PDF text extraction, structure-aware chunking, and embedding."""

    def __init__(
        self,
        *,
        parser: PyMuPDFParser,
        chunker: StructureAwareChunker,
        embedder: EmbeddingProvider,
    ) -> None:
        self._parser = parser
        self._chunker = chunker
        self._embedder = embedder

    @classmethod
    def from_settings(cls, settings: Settings) -> "IngestionPipeline":
        """Construct the default ingestion pipeline from application settings."""
        return cls(
            parser=PyMuPDFParser(),
            chunker=StructureAwareChunker(
                chunk_size=settings.chunk_size_chars,
                chunk_overlap=settings.chunk_overlap_chars,
            ),
            embedder=SentenceTransformerEmbedder.from_settings(settings),
        )

    def run(self, pdf_path: Path, *, document_id: UUID) -> IngestionPipelineResult:
        """Execute parsing, chunking, and embedding for a stored PDF file."""
        parsed_doc = self._parser.parse(pdf_path)
        chunks = self._chunker.chunk_document(parsed_doc, document_id=document_id)
        embeddings = self._embedder.embed_documents([chunk.content for chunk in chunks])
        return IngestionPipelineResult(
            page_count=parsed_doc.page_count,
            chunks=chunks,
            embeddings=embeddings,
        )
