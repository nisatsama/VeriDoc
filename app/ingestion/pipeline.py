"""End-to-end ingestion pipeline: parse -> structure -> NLP enrich -> chunk -> embed."""

from dataclasses import dataclass
from pathlib import Path
from uuid import UUID

from app.core.config import Settings
from app.ingestion.base import DocumentParserProtocol
from app.ingestion.chunker import DocumentChunkData, StructureAwareChunker
from app.ingestion.embeddings import EmbeddingProvider, SentenceTransformerEmbedder
from app.ingestion.models import DocumentMetadata, ParsedDocument
from app.ingestion.registry import ParserRegistry, build_default_parser_registry
from app.nlp.enrichment import NLPEnrichmentService
from app.nlp.models import NLPEnrichmentResult


@dataclass(frozen=True, slots=True)
class IngestionPipelineResult:
    """Output produced by parsing, enriching, chunking, and embedding a document."""

    page_count: int
    chunks: list[DocumentChunkData]
    embeddings: list[list[float]]
    source_format: str = "pdf"
    metadata: DocumentMetadata | None = None
    enrichment: NLPEnrichmentResult | None = None
    section_count: int = 0
    table_count: int = 0


class IngestionPipeline:
    """Coordinates multi-format extraction, optional NLP enrichment, chunking, and embedding."""

    def __init__(
        self,
        *,
        parser: ParserRegistry | DocumentParserProtocol,
        chunker: StructureAwareChunker,
        embedder: EmbeddingProvider,
        enrichment_service: NLPEnrichmentService | None = None,
    ) -> None:
        self._parser = parser
        self._chunker = chunker
        self._embedder = embedder
        self._enrichment_service = enrichment_service

    @classmethod
    def from_settings(cls, settings: Settings) -> "IngestionPipeline":
        """Construct the default multi-format ingestion pipeline from Settings."""
        enrichment_service = (
            NLPEnrichmentService(
                max_keyphrases=settings.nlp_max_keyphrases,
                max_entities=settings.nlp_max_entities,
                summary_sentences=settings.nlp_summary_sentences,
            )
            if settings.nlp_enrichment_enabled
            else None
        )
        return cls(
            parser=build_default_parser_registry(
                max_pdf_pages=settings.max_pdf_pages,
                docx_max_uncompressed_bytes=settings.docx_max_uncompressed_bytes,
                docx_max_compression_ratio=settings.docx_max_compression_ratio,
                docx_max_archive_entries=settings.docx_max_archive_entries,
            ),
            chunker=StructureAwareChunker(
                chunk_size=settings.chunk_size_chars,
                chunk_overlap=settings.chunk_overlap_chars,
            ),
            embedder=SentenceTransformerEmbedder.from_settings(settings),
            enrichment_service=enrichment_service,
        )

    def run(self, file_path: Path, *, document_id: UUID) -> IngestionPipelineResult:
        """Execute parsing, optional NLP enrichment, chunking, and embedding."""
        parsed_doc: ParsedDocument = self._parser.parse(file_path)

        enrichment: NLPEnrichmentResult | None = None
        if self._enrichment_service is not None:
            enrichment = self._enrichment_service.enrich(
                parsed_doc.full_text,
                title=parsed_doc.metadata.title,
            )

        chunks = self._chunker.chunk_document(parsed_doc, document_id=document_id)
        embeddings = self._embedder.embed_documents([chunk.content for chunk in chunks])
        return IngestionPipelineResult(
            page_count=parsed_doc.page_count,
            chunks=chunks,
            embeddings=embeddings,
            source_format=parsed_doc.source_format,
            metadata=parsed_doc.metadata,
            enrichment=enrichment,
            section_count=len(parsed_doc.sections),
            table_count=len(parsed_doc.tables),
        )
