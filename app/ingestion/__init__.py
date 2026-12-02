"""Document ingestion pipeline components (PDF parsing, chunking, and embeddings)."""

from app.ingestion.chunker import DocumentChunkData, StructureAwareChunker
from app.ingestion.embeddings import (
    EmbeddingProvider,
    SentenceTransformerEmbedder,
    l2_normalize,
)
from app.ingestion.pdf_parser import (
    ParsedDocument,
    ParsedPage,
    PyMuPDFParser,
    normalize_extracted_text,
)

__all__ = [
    "DocumentChunkData",
    "EmbeddingProvider",
    "ParsedDocument",
    "ParsedPage",
    "PyMuPDFParser",
    "SentenceTransformerEmbedder",
    "StructureAwareChunker",
    "l2_normalize",
    "normalize_extracted_text",
]
