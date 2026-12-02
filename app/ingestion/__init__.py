"""Document ingestion pipeline components (PDF parsing, chunking, embeddings, pipeline)."""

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
from app.ingestion.pipeline import IngestionPipeline, IngestionPipelineResult

__all__ = [
    "DocumentChunkData",
    "EmbeddingProvider",
    "IngestionPipeline",
    "IngestionPipelineResult",
    "ParsedDocument",
    "ParsedPage",
    "PyMuPDFParser",
    "SentenceTransformerEmbedder",
    "StructureAwareChunker",
    "l2_normalize",
    "normalize_extracted_text",
]
