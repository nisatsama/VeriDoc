"""Unit tests for deterministic CitationService verification rules."""

import uuid
from types import SimpleNamespace

import pytest
from app.core.config import Settings
from app.core.constants import (
    CitationVerificationStatus,
    DocumentStatus,
    Environment,
    LLMProviderName,
    LogFormat,
)
from app.llm.output_parser import EvidenceReference
from app.llm.providers.mock import MockLLMProvider
from app.repositories.chunk_repository import PersistedChunkRecord
from app.retrieval.models import RetrievedChunk
from app.schemas.chat import ChatQueryRequest
from app.services.citation_service import CitationService, normalize_quote_whitespace
from app.services.generation_service import GenerationService
from app.services.retrieval_service import RetrievalResult
from sqlalchemy.exc import SQLAlchemyError


class _FakeChunkLookup:
    def __init__(self, records: dict[uuid.UUID, PersistedChunkRecord]) -> None:
        self._records = records

    async def get_chunks_with_documents_by_ids(
        self, chunk_ids: list[uuid.UUID] | tuple[uuid.UUID, ...]
    ) -> dict[uuid.UUID, PersistedChunkRecord]:
        return {cid: self._records[cid] for cid in chunk_ids if cid in self._records}


class _FakeDocumentLookup:
    def __init__(self, docs: dict[uuid.UUID, DocumentStatus]) -> None:
        self._docs = docs

    async def get_by_ids(self, document_ids: list[uuid.UUID]) -> list[SimpleNamespace]:
        return [
            SimpleNamespace(id=doc_id, status=self._docs[doc_id].value)
            for doc_id in document_ids
            if doc_id in self._docs
        ]


def _make_fixture_env() -> tuple[
    uuid.UUID,
    uuid.UUID,
    uuid.UUID,
    uuid.UUID,
    RetrievedChunk,
    CitationService,
]:
    doc_a = uuid.uuid4()
    doc_b = uuid.uuid4()
    chunk_retrieved = uuid.uuid4()
    chunk_unretrieved = uuid.uuid4()

    content_a = (
        "Section 4.2: Employees become eligible for   paid annual leave\n"
        "after completing 12 months of continuous service."
    )
    content_b = "Contractors are billed monthly."

    retrieved = RetrievedChunk(
        chunk_id=chunk_retrieved,
        document_id=doc_a,
        filename="hr_policy.pdf",
        content=content_a,
        page_number=3,
        chunk_index=0,
        token_count=18,
        rrf_score=0.032,
        lexical_rank=1,
        vector_score=0.88,
    )

    persisted_records = {
        chunk_retrieved: PersistedChunkRecord(
            chunk_id=chunk_retrieved,
            document_id=doc_a,
            document_status=DocumentStatus.COMPLETED.value,
            filename="hr_policy.pdf",
            page_number=3,
            chunk_index=0,
            content=content_a,
        ),
        chunk_unretrieved: PersistedChunkRecord(
            chunk_id=chunk_unretrieved,
            document_id=doc_b,
            document_status=DocumentStatus.COMPLETED.value,
            filename="contractor_guide.pdf",
            page_number=7,
            chunk_index=1,
            content=content_b,
        ),
    }
    doc_statuses = {
        doc_a: DocumentStatus.COMPLETED,
        doc_b: DocumentStatus.COMPLETED,
    }
    service = CitationService(
        chunk_repository=_FakeChunkLookup(persisted_records),  # type: ignore[arg-type]
        document_repository=_FakeDocumentLookup(doc_statuses),  # type: ignore[arg-type]
    )
    return doc_a, doc_b, chunk_retrieved, chunk_unretrieved, retrieved, service


@pytest.mark.unit
async def test_valid_exact_and_whitespace_normalized_quote_passes() -> None:
    doc_a, _doc_b, chunk_id, _unret, retrieved, service = _make_fixture_env()

    exact_ref = EvidenceReference(
        document_id=doc_a,
        chunk_id=chunk_id,
        filename="hr_policy.pdf",
        page_number=3,
        quoted_text="Employees become eligible for paid annual leave after completing 12 months",
    )
    report = await service.verify_citations([exact_ref], retrieved_chunks=[retrieved])
    assert report.valid_count == 1
    assert report.invalid_count == 0
    assert report.verified_citations[0].document_id == doc_a
    assert report.verified_citations[0].chunk_id == chunk_id
    assert report.verified_citations[0].filename == "hr_policy.pdf"
    assert report.verified_citations[0].page_number == 3
    assert normalize_quote_whitespace("foo\n  bar\t baz") == "foo bar baz"


@pytest.mark.unit
async def test_rejects_fabricated_ids_cross_doc_scope_and_unretrieved() -> None:
    doc_a, doc_b, chunk_a, chunk_unretrieved, retrieved_a, service = _make_fixture_env()

    # Include completed chunk belonging to doc_b in DB lookup & retrieved list for scope test
    extra_b_chunk = RetrievedChunk(
        chunk_id=chunk_unretrieved,
        document_id=doc_b,
        filename="contractor_guide.pdf",
        content="Contractors are billed monthly.",
        page_number=7,
        chunk_index=1,
        token_count=5,
        rrf_score=0.015,
    )

    # 1. Fabricated document_id
    r_bad_doc = EvidenceReference(
        document_id=uuid.uuid4(),
        chunk_id=chunk_a,
        filename="hr_policy.pdf",
        page_number=3,
        quoted_text="paid annual leave",
    )
    # 2. Fabricated chunk_id
    r_bad_chunk = EvidenceReference(
        document_id=doc_a,
        chunk_id=uuid.uuid4(),
        filename="hr_policy.pdf",
        page_number=3,
        quoted_text="paid annual leave",
    )
    # 3. Cross-document mismatch (doc_a paired with chunk belonging to doc_b)
    r_cross_doc = EvidenceReference(
        document_id=doc_a,
        chunk_id=chunk_unretrieved,
        filename="hr_policy.pdf",
        page_number=7,
        quoted_text="Contractors are billed monthly.",
    )
    # 4. Valid DB chunk belonging to doc_b, NOT retrieved for this query
    r_not_retrieved = EvidenceReference(
        document_id=doc_b,
        chunk_id=chunk_unretrieved,
        filename="contractor_guide.pdf",
        page_number=7,
        quoted_text="Contractors are billed monthly.",
    )

    report = await service.verify_citations(
        [r_bad_doc, r_bad_chunk, r_cross_doc, r_not_retrieved],
        retrieved_chunks=[retrieved_a],
    )
    assert report.valid_count == 0
    assert report.invalid_count == 4
    assert report.rejected_citations[0].status == CitationVerificationStatus.INVALID
    assert report.rejected_citations[1].status == CitationVerificationStatus.INVALID
    assert report.rejected_citations[2].status == CitationVerificationStatus.INVALID
    assert report.rejected_citations[3].status == CitationVerificationStatus.NOT_RETRIEVED

    # 5. Outside requested document_ids scope (even when chunk was in retrieved list)
    r_out_of_scope = EvidenceReference(
        document_id=doc_b,
        chunk_id=chunk_unretrieved,
        filename="contractor_guide.pdf",
        page_number=7,
        quoted_text="Contractors are billed monthly.",
    )
    scope_report = await service.verify_citations(
        [r_out_of_scope],
        retrieved_chunks=[retrieved_a, extra_b_chunk],
        scoped_document_ids=[doc_a],
    )
    assert scope_report.valid_count == 0
    assert scope_report.invalid_count == 1
    assert scope_report.rejected_citations[0].status == CitationVerificationStatus.INVALID


@pytest.mark.unit
async def test_rejects_metadata_and_quote_mismatches() -> None:
    doc_a, _doc_b, chunk_a, _unret, retrieved, service = _make_fixture_env()

    wrong_page = EvidenceReference(
        document_id=doc_a,
        chunk_id=chunk_a,
        filename="hr_policy.pdf",
        page_number=99,
        quoted_text="paid annual leave",
    )
    wrong_filename = EvidenceReference(
        document_id=doc_a,
        chunk_id=chunk_a,
        filename="fake_handbook.pdf",
        page_number=3,
        quoted_text="paid annual leave",
    )
    fabricated_quote = EvidenceReference(
        document_id=doc_a,
        chunk_id=chunk_a,
        filename="hr_policy.pdf",
        page_number=3,
        quoted_text="Employees receive a $10,000 signing bonus.",
    )
    modified_quote = EvidenceReference(
        document_id=doc_a,
        chunk_id=chunk_a,
        filename="hr_policy.pdf",
        page_number=3,
        quoted_text="after completing 6 months of continuous service.",
    )
    empty_quote = EvidenceReference(
        document_id=doc_a,
        chunk_id=chunk_a,
        filename="hr_policy.pdf",
        page_number=3,
        quoted_text="   ",
    )

    report = await service.verify_citations(
        [wrong_page, wrong_filename, fabricated_quote, modified_quote, empty_quote],
        retrieved_chunks=[retrieved],
    )
    assert report.valid_count == 0
    assert report.invalid_count == 5
    statuses = [detail.status for detail in report.rejected_citations]
    assert statuses == [
        CitationVerificationStatus.METADATA_MISMATCH,
        CitationVerificationStatus.METADATA_MISMATCH,
        CitationVerificationStatus.QUOTE_MISMATCH,
        CitationVerificationStatus.QUOTE_MISMATCH,
        CitationVerificationStatus.QUOTE_MISMATCH,
    ]


@pytest.mark.unit
async def test_rejects_malformed_missing_metadata_and_duplicates() -> None:
    doc_a, _doc_b, chunk_a, _unret, retrieved, service = _make_fixture_env()

    valid_ref = EvidenceReference(
        document_id=doc_a,
        chunk_id=chunk_a,
        filename="hr_policy.pdf",
        page_number=3,
        quoted_text="paid annual leave",
    )
    duplicate_ref = EvidenceReference(
        document_id=doc_a,
        chunk_id=chunk_a,
        filename="hr_policy.pdf",
        page_number=3,
        quoted_text="paid   annual leave",
    )
    missing_filename = EvidenceReference(
        document_id=doc_a,
        chunk_id=chunk_a,
        filename=None,
        page_number=3,
        quoted_text="paid annual leave",
    )
    missing_page = EvidenceReference(
        document_id=doc_a,
        chunk_id=chunk_a,
        filename="hr_policy.pdf",
        page_number=None,
        quoted_text="paid annual leave",
    )
    missing_quote = EvidenceReference(
        document_id=doc_a,
        chunk_id=chunk_a,
        filename="hr_policy.pdf",
        page_number=3,
        quoted_text=None,
    )
    malformed_dict = {"document_id": "not-a-uuid", "chunk_id": 12345, "page_number": True}
    malformed_scalar = "invalid-citation-string"

    report = await service.verify_citations(
        [
            valid_ref,
            duplicate_ref,
            missing_filename,
            missing_page,
            missing_quote,
            malformed_dict,
            malformed_scalar,
        ],
        retrieved_chunks=[retrieved],
    )
    assert report.valid_count == 1
    assert report.invalid_count == 6
    assert report.verified_citations[0].chunk_id == chunk_a
    assert all(
        detail.status == CitationVerificationStatus.INVALID for detail in report.rejected_citations
    )


@pytest.mark.unit
async def test_authoritative_db_catches_tampered_retrieved_chunk_metadata() -> None:
    """Verifier relies on PostgreSQL persisted metadata even if retrieved chunk object is stale."""
    doc_a, _doc_b, chunk_a, _unret, retrieved, service = _make_fixture_env()
    tampered_retrieved = RetrievedChunk(
        chunk_id=chunk_a,
        document_id=doc_a,
        filename="spoofed_model_filename.pdf",
        content="Spoofed content not in PostgreSQL.",
        page_number=99,
        chunk_index=0,
        token_count=5,
        rrf_score=0.02,
    )
    spoofed_ref = EvidenceReference(
        document_id=doc_a,
        chunk_id=chunk_a,
        filename="spoofed_model_filename.pdf",
        page_number=99,
        quoted_text="Spoofed content",
    )
    report = await service.verify_citations([spoofed_ref], retrieved_chunks=[tampered_retrieved])
    assert report.valid_count == 0
    assert report.invalid_count == 1
    assert report.rejected_citations[0].status == CitationVerificationStatus.METADATA_MISMATCH
    assert retrieved.filename == "hr_policy.pdf"


class _FailingChunkLookup:
    async def get_chunks_with_documents_by_ids(
        self,
        chunk_ids: list[uuid.UUID] | tuple[uuid.UUID, ...],  # noqa: ARG002
    ) -> dict[uuid.UUID, PersistedChunkRecord]:
        raise SQLAlchemyError("Simulated PostgreSQL connection drop")


class _StubRetrievalForDbErr:
    def __init__(self, chunk: RetrievedChunk) -> None:
        self._chunk = chunk

    async def retrieve(self, query: str, **_: object) -> RetrievalResult:
        return RetrievalResult(
            query=query,
            chunks=[self._chunk],
            lexical_hit_count=1,
            vector_hit_count=1,
        )


class _RecordingQueryRepo:
    def __init__(self) -> None:
        self.records: list[object] = []

    async def create(self, query_log: object) -> object:
        self.records.append(query_log)
        return query_log

    async def rollback(self) -> None:
        return None


@pytest.mark.unit
async def test_database_error_propagates_and_never_accepts_citations() -> None:
    """Database lookup failures abort verification cleanly rather than accepting citations."""
    doc_a, _doc_b, chunk_a, _unret, retrieved, _svc = _make_fixture_env()
    failing_service = CitationService(
        chunk_repository=_FailingChunkLookup(),  # type: ignore[arg-type]
    )
    ref = EvidenceReference(
        document_id=doc_a,
        chunk_id=chunk_a,
        filename="hr_policy.pdf",
        page_number=3,
        quoted_text="paid annual leave",
    )

    with pytest.raises(SQLAlchemyError, match="Simulated PostgreSQL connection drop"):
        await failing_service.verify_citations([ref], retrieved_chunks=[retrieved])

    repo = _RecordingQueryRepo()
    gen_service = GenerationService(
        retrieval_service=_StubRetrievalForDbErr(retrieved),
        llm_provider=MockLLMProvider(),
        query_repository=repo,  # type: ignore[arg-type]
        settings=Settings(
            _env_file=None,  # type: ignore[call-arg]
            app_env=Environment.TEST,
            log_format=LogFormat.JSON,
            llm_provider=LLMProviderName.MOCK,
        ),
        citation_service=failing_service,
    )
    with pytest.raises(SQLAlchemyError, match="Simulated PostgreSQL connection drop"):
        await gen_service.answer_question(ChatQueryRequest(question="When is paid annual leave?"))
    assert repo.records == []


@pytest.mark.unit
async def test_citation_service_and_generation_service_fail_closed_without_repository() -> None:
    """Default CitationService refuses in-memory fallback and GenerationService requires it."""
    doc_a, _doc_b, chunk_a, _unret, retrieved, _svc = _make_fixture_env()
    ref = EvidenceReference(
        document_id=doc_a,
        chunk_id=chunk_a,
        filename="hr_policy.pdf",
        page_number=3,
        quoted_text="paid annual leave",
    )

    unbacked = CitationService()
    with pytest.raises(RuntimeError, match="chunk_repository"):
        await unbacked.verify_citations([ref], retrieved_chunks=[retrieved])

    opted_in = CitationService(allow_in_memory_fallback=True)
    report = await opted_in.verify_citations([ref], retrieved_chunks=[retrieved])
    assert report.valid_count == 1

    with pytest.raises(ValueError, match="CitationService"):
        GenerationService(
            retrieval_service=_StubRetrievalForDbErr(retrieved),
            llm_provider=MockLLMProvider(),
            query_repository=_RecordingQueryRepo(),  # type: ignore[arg-type]
            settings=Settings(
                _env_file=None,  # type: ignore[call-arg]
                app_env=Environment.TEST,
                log_format=LogFormat.JSON,
                llm_provider=LLMProviderName.MOCK,
            ),
        )
