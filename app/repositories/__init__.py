"""Repository package for SQLAlchemy data access."""

from app.repositories.chunk_repository import ChunkRepository, ChunkSearchResult
from app.repositories.document_repository import DocumentRepository
from app.repositories.ingestion_repository import (
    ClaimResult,
    ClaimStatus,
    FailureOutcome,
    IngestionJobRepository,
    StaleJobTarget,
)

__all__ = [
    "ChunkRepository",
    "ChunkSearchResult",
    "ClaimResult",
    "ClaimStatus",
    "DocumentRepository",
    "FailureOutcome",
    "IngestionJobRepository",
    "StaleJobTarget",
]
