"""Deterministic citation verification against PostgreSQL and retrieved evidence."""

import logging
import re
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any, Protocol
from uuid import UUID

from app.core.constants import CitationVerificationStatus, DocumentStatus
from app.db.models.document import Document
from app.llm.output_parser import EvidenceReference
from app.repositories.chunk_repository import PersistedChunkRecord
from app.retrieval.models import RetrievedChunk

logger = logging.getLogger(__name__)

_WHITESPACE_RE = re.compile(r"\s+")


def normalize_quote_whitespace(text: str) -> str:
    """Collapse consecutive whitespace to single spaces while preserving case, digits, and wording.

    Explicitly documented normalization policy:
    - Handles PDF line-wrap spacing differences (newlines/tabs/multiple spaces).
    - Preserves exact characters, case, punctuation, and numeric values so modified
      quotations cannot pass verification.
    """
    return _WHITESPACE_RE.sub(" ", text).strip()


class ChunkLookupProtocol(Protocol):
    """Protocol for authoritative persisted chunk lookups."""

    async def get_chunks_with_documents_by_ids(
        self,
        chunk_ids: Sequence[UUID],
    ) -> dict[UUID, PersistedChunkRecord]:
        """Fetch persisted chunk + document records keyed by chunk UUID."""


class DocumentLookupProtocol(Protocol):
    """Protocol for authoritative persisted document lookups."""

    async def get_by_ids(self, document_ids: Sequence[UUID]) -> list[Document]:
        """Fetch persisted documents matching any UUID in document_ids."""


@dataclass(frozen=True, slots=True)
class VerifiedCitation:
    """Authoritative verified citation safe to expose to API consumers."""

    document_id: UUID
    chunk_id: UUID
    filename: str
    page_number: int
    quoted_text: str


@dataclass(frozen=True, slots=True)
class RejectedCitationDetail:
    """Audit detail describing why a submitted citation failed verification."""

    document_id: str | None
    chunk_id: str | None
    status: CitationVerificationStatus
    reason: str


@dataclass(frozen=True, slots=True)
class CitationVerificationReport:
    """Outcome of deterministic verification across all submitted citations."""

    verified_citations: tuple[VerifiedCitation, ...]
    rejected_citations: tuple[RejectedCitationDetail, ...]
    total_submitted: int
    valid_count: int
    invalid_count: int


@dataclass(frozen=True, slots=True)
class _ParsedCitationFields:
    document_id: UUID
    chunk_id: UUID
    filename: str
    page_number: int
    quoted_text: str


def _parse_uuid_value(value: Any) -> UUID | None:
    if isinstance(value, UUID):
        return value
    if isinstance(value, str):
        cleaned = value.strip()
        if not cleaned:
            return None
        try:
            return UUID(cleaned)
        except ValueError:
            return None
    return None


def _get_field(raw_ref: Any, name: str) -> Any:
    if isinstance(raw_ref, dict):
        return raw_ref.get(name)
    return getattr(raw_ref, name, None)


def _safe_str_id(raw_ref: Any, name: str) -> str | None:
    if not isinstance(raw_ref, dict | EvidenceReference) and not hasattr(raw_ref, name):
        return None
    val = _get_field(raw_ref, name)
    if val is None:
        return None
    return str(val)[:64]


def _extract_citation_fields(
    raw_ref: Any,
) -> tuple[_ParsedCitationFields | None, RejectedCitationDetail | None]:
    """Extract and type-check submitted citation fields without trusting model metadata."""
    if not isinstance(raw_ref, dict | EvidenceReference) and not (
        hasattr(raw_ref, "document_id") and hasattr(raw_ref, "chunk_id")
    ):
        return None, RejectedCitationDetail(
            document_id=None,
            chunk_id=None,
            status=CitationVerificationStatus.INVALID,
            reason="Malformed citation structure.",
        )

    raw_doc = _get_field(raw_ref, "document_id")
    raw_chunk = _get_field(raw_ref, "chunk_id")
    doc_str = _safe_str_id(raw_ref, "document_id")
    chunk_str = _safe_str_id(raw_ref, "chunk_id")

    doc_uuid = _parse_uuid_value(raw_doc)
    chunk_uuid = _parse_uuid_value(raw_chunk)
    if doc_uuid is None or chunk_uuid is None:
        return None, RejectedCitationDetail(
            document_id=doc_str,
            chunk_id=chunk_str,
            status=CitationVerificationStatus.INVALID,
            reason="Citation has missing or invalid UUID identifier.",
        )

    raw_filename = _get_field(raw_ref, "filename")
    if not isinstance(raw_filename, str) or not raw_filename.strip():
        return None, RejectedCitationDetail(
            document_id=str(doc_uuid),
            chunk_id=str(chunk_uuid),
            status=CitationVerificationStatus.INVALID,
            reason="Citation is missing authoritative filename metadata.",
        )

    raw_page = _get_field(raw_ref, "page_number")
    if isinstance(raw_page, bool) or not isinstance(raw_page, int) or raw_page < 1:
        return None, RejectedCitationDetail(
            document_id=str(doc_uuid),
            chunk_id=str(chunk_uuid),
            status=CitationVerificationStatus.INVALID,
            reason="Citation is missing or has invalid page_number metadata.",
        )

    raw_quote = _get_field(raw_ref, "quoted_text")
    if raw_quote is None or not isinstance(raw_quote, str):
        return None, RejectedCitationDetail(
            document_id=str(doc_uuid),
            chunk_id=str(chunk_uuid),
            status=CitationVerificationStatus.INVALID,
            reason="Citation is missing quoted_text excerpt.",
        )

    cleaned_quote = raw_quote.strip()
    if not cleaned_quote:
        return None, RejectedCitationDetail(
            document_id=str(doc_uuid),
            chunk_id=str(chunk_uuid),
            status=CitationVerificationStatus.QUOTE_MISMATCH,
            reason="Citation quoted_text must not be empty.",
        )

    return (
        _ParsedCitationFields(
            document_id=doc_uuid,
            chunk_id=chunk_uuid,
            filename=raw_filename.strip(),
            page_number=raw_page,
            quoted_text=cleaned_quote,
        ),
        None,
    )


class CitationService:
    """Independently verifies every generated citation against PostgreSQL and retrieval evidence."""

    def __init__(
        self,
        *,
        chunk_repository: ChunkLookupProtocol | None = None,
        document_repository: DocumentLookupProtocol | None = None,
        allow_in_memory_fallback: bool = False,
    ) -> None:
        self._chunk_repository = chunk_repository
        self._document_repository = document_repository
        self._allow_in_memory_fallback = allow_in_memory_fallback

    async def verify_citations(
        self,
        raw_citations: Sequence[Any],
        *,
        retrieved_chunks: Sequence[RetrievedChunk],
        scoped_document_ids: Sequence[UUID] | None = None,
    ) -> CitationVerificationReport:
        """Verify all submitted citations deterministically and strip any invalid entries."""
        if not raw_citations:
            return CitationVerificationReport(
                verified_citations=(),
                rejected_citations=(),
                total_submitted=0,
                valid_count=0,
                invalid_count=0,
            )

        retrieved_by_id: dict[UUID, RetrievedChunk] = {
            chunk.chunk_id: chunk for chunk in retrieved_chunks
        }
        scoped_set: set[UUID] | None = set(scoped_document_ids) if scoped_document_ids else None

        parsed_entries: list[tuple[int, _ParsedCitationFields]] = []
        rejected_by_index: dict[int, RejectedCitationDetail] = {}

        for idx, raw_ref in enumerate(raw_citations):
            parsed, err = _extract_citation_fields(raw_ref)
            if err is not None or parsed is None:
                assert err is not None
                rejected_by_index[idx] = err
            else:
                parsed_entries.append((idx, parsed))

        persisted_chunks, persisted_doc_statuses = await self._load_authoritative_records(
            parsed_entries=[entry for _, entry in parsed_entries],
            retrieved_chunks=retrieved_chunks,
        )

        verified: list[VerifiedCitation] = []
        seen_keys: set[tuple[UUID, UUID, str]] = set()

        for idx, entry in parsed_entries:
            failure = self._verify_single_entry(
                entry=entry,
                scoped_set=scoped_set,
                retrieved_by_id=retrieved_by_id,
                persisted_chunks=persisted_chunks,
                persisted_doc_statuses=persisted_doc_statuses,
                seen_keys=seen_keys,
            )
            if failure is not None:
                rejected_by_index[idx] = failure
                continue

            authoritative = persisted_chunks[entry.chunk_id]
            norm_quote = normalize_quote_whitespace(entry.quoted_text)
            seen_keys.add((authoritative.document_id, authoritative.chunk_id, norm_quote))
            verified.append(
                VerifiedCitation(
                    document_id=authoritative.document_id,
                    chunk_id=authoritative.chunk_id,
                    filename=authoritative.filename,
                    page_number=authoritative.page_number,
                    quoted_text=entry.quoted_text,
                )
            )

        rejected = tuple(rejected_by_index[idx] for idx in sorted(rejected_by_index))
        return CitationVerificationReport(
            verified_citations=tuple(verified),
            rejected_citations=rejected,
            total_submitted=len(raw_citations),
            valid_count=len(verified),
            invalid_count=len(rejected),
        )

    async def _load_authoritative_records(
        self,
        *,
        parsed_entries: Sequence[_ParsedCitationFields],
        retrieved_chunks: Sequence[RetrievedChunk],
    ) -> tuple[dict[UUID, PersistedChunkRecord], dict[UUID, str]]:
        """Load persisted chunk and document records from PostgreSQL (or test evidence fallback)."""
        if not parsed_entries:
            return {}, {}

        chunk_ids = [entry.chunk_id for entry in parsed_entries]
        doc_ids = [entry.document_id for entry in parsed_entries]

        if self._chunk_repository is not None:
            persisted_chunks = await self._chunk_repository.get_chunks_with_documents_by_ids(
                chunk_ids
            )
            doc_statuses: dict[UUID, str] = {
                record.document_id: record.document_status for record in persisted_chunks.values()
            }
            if self._document_repository is not None:
                docs = await self._document_repository.get_by_ids(doc_ids)
                for doc in docs:
                    doc_statuses[doc.id] = doc.status
            return persisted_chunks, doc_statuses

        if not self._allow_in_memory_fallback:
            raise RuntimeError(
                "CitationService requires a persisted chunk_repository for authoritative "
                "verification. Pass allow_in_memory_fallback=True only in isolated unit tests."
            )

        # Explicitly opted-in offline fallback when no DB repository is wired (unit tests only).
        persisted_chunks = {
            chunk.chunk_id: PersistedChunkRecord(
                chunk_id=chunk.chunk_id,
                document_id=chunk.document_id,
                document_status=DocumentStatus.COMPLETED.value,
                filename=chunk.filename,
                page_number=chunk.page_number,
                chunk_index=chunk.chunk_index,
                content=chunk.content,
            )
            for chunk in retrieved_chunks
        }
        doc_statuses = {
            chunk.document_id: DocumentStatus.COMPLETED.value for chunk in retrieved_chunks
        }
        return persisted_chunks, doc_statuses

    @staticmethod
    def _verify_single_entry(
        *,
        entry: _ParsedCitationFields,
        scoped_set: set[UUID] | None,
        retrieved_by_id: dict[UUID, RetrievedChunk],
        persisted_chunks: dict[UUID, PersistedChunkRecord],
        persisted_doc_statuses: dict[UUID, str],
        seen_keys: set[tuple[UUID, UUID, str]],
    ) -> RejectedCitationDetail | None:
        doc_str = str(entry.document_id)
        chunk_str = str(entry.chunk_id)

        if scoped_set is not None and entry.document_id not in scoped_set:
            return RejectedCitationDetail(
                document_id=doc_str,
                chunk_id=chunk_str,
                status=CitationVerificationStatus.INVALID,
                reason="Cited document is outside the requested document scope.",
            )

        doc_status = persisted_doc_statuses.get(entry.document_id)
        if doc_status is None:
            return RejectedCitationDetail(
                document_id=doc_str,
                chunk_id=chunk_str,
                status=CitationVerificationStatus.INVALID,
                reason="Cited document does not exist.",
            )
        if doc_status != DocumentStatus.COMPLETED.value:
            return RejectedCitationDetail(
                document_id=doc_str,
                chunk_id=chunk_str,
                status=CitationVerificationStatus.METADATA_MISMATCH,
                reason="Cited document has not completed ingestion.",
            )

        authoritative = persisted_chunks.get(entry.chunk_id)
        if authoritative is None:
            return RejectedCitationDetail(
                document_id=doc_str,
                chunk_id=chunk_str,
                status=CitationVerificationStatus.INVALID,
                reason="Cited chunk does not exist.",
            )

        if authoritative.document_id != entry.document_id:
            return RejectedCitationDetail(
                document_id=doc_str,
                chunk_id=chunk_str,
                status=CitationVerificationStatus.INVALID,
                reason="Cited chunk belongs to a different document than specified.",
            )

        if scoped_set is not None and authoritative.document_id not in scoped_set:
            return RejectedCitationDetail(
                document_id=doc_str,
                chunk_id=chunk_str,
                status=CitationVerificationStatus.INVALID,
                reason="Persisted chunk document is outside the requested document scope.",
            )

        retrieved_chunk = retrieved_by_id.get(entry.chunk_id)
        if retrieved_chunk is None:
            return RejectedCitationDetail(
                document_id=doc_str,
                chunk_id=chunk_str,
                status=CitationVerificationStatus.NOT_RETRIEVED,
                reason="Cited chunk was not retrieved for the current query.",
            )

        if retrieved_chunk.document_id != authoritative.document_id:
            return RejectedCitationDetail(
                document_id=doc_str,
                chunk_id=chunk_str,
                status=CitationVerificationStatus.INVALID,
                reason="Retrieved chunk ownership does not match persisted record.",
            )

        if entry.page_number != authoritative.page_number:
            return RejectedCitationDetail(
                document_id=doc_str,
                chunk_id=chunk_str,
                status=CitationVerificationStatus.METADATA_MISMATCH,
                reason="Cited page_number does not match persisted chunk metadata.",
            )

        if entry.filename != authoritative.filename.strip():
            return RejectedCitationDetail(
                document_id=doc_str,
                chunk_id=chunk_str,
                status=CitationVerificationStatus.METADATA_MISMATCH,
                reason="Cited filename does not match persisted document metadata.",
            )

        norm_quote = normalize_quote_whitespace(entry.quoted_text)
        norm_content = normalize_quote_whitespace(authoritative.content)
        if not norm_quote or norm_quote not in norm_content:
            return RejectedCitationDetail(
                document_id=doc_str,
                chunk_id=chunk_str,
                status=CitationVerificationStatus.QUOTE_MISMATCH,
                reason="Cited quoted_text does not match persisted chunk content.",
            )

        dedupe_key = (authoritative.document_id, authoritative.chunk_id, norm_quote)
        if dedupe_key in seen_keys:
            return RejectedCitationDetail(
                document_id=doc_str,
                chunk_id=chunk_str,
                status=CitationVerificationStatus.INVALID,
                reason="Duplicate citation reference.",
            )

        return None
