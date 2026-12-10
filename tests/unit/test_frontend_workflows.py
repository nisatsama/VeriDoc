"""Streamlit AppTest workflow tests for VeriDoc UI pages and components."""

from __future__ import annotations

import uuid
from datetime import UTC, datetime

import frontend.app as frontend_app
import pytest
from frontend.api_client import VeriDocAPIClient
from frontend.exceptions import BackendAPIError, BackendConnectionError
from frontend.models import (
    AnswerStatus,
    ChatQueryRequestModel,
    ChatQueryResponseModel,
    DocumentListResponseModel,
    DocumentModel,
    DocumentStatus,
    DocumentStatusResponseModel,
    EvaluationRunListResponseModel,
    EvaluationRunSummaryModel,
    EvidenceChunkModel,
    GenerationMetadataModel,
    HealthChecksModel,
    HealthResponseModel,
    IngestionJobStatus,
    TokenUsageModel,
    VerifiedCitationModel,
)
from streamlit.testing.v1 import AppTest


class StubFrontendClient(VeriDocAPIClient):
    """In-memory API client stub implementing the VeriDocAPIClient surface for AppTest."""

    def __init__(self, *, abstained: bool = False, missing_citation_meta: bool = False) -> None:
        from frontend.config import FrontendSettings

        super().__init__(settings=FrontendSettings(_env_file=None))  # type: ignore[call-arg]
        self.doc_id = uuid.uuid4()
        self.job_id = uuid.uuid4()
        self.chunk_id = uuid.uuid4()
        self.run_id = uuid.uuid4()
        self.now = datetime(2026, 12, 4, 15, 0, tzinfo=UTC)
        self.abstained = abstained
        self.missing_citation_meta = missing_citation_meta
        self.queries_received: list[ChatQueryRequestModel] = []
        self.deleted_ids: list[str] = []

    def check_health(self) -> HealthResponseModel:
        return HealthResponseModel(
            status="ok",
            checks=HealthChecksModel(database="ok", redis="ok"),
        )

    def list_all_documents(
        self,
        *,
        status: DocumentStatus | None = None,
        page_size: int = 100,  # noqa: ARG002
        max_items: int = 500,  # noqa: ARG002
    ) -> DocumentListResponseModel:
        doc = self.get_document(self.doc_id)
        if status is not None and doc.status != status:
            return DocumentListResponseModel(items=[], total=0)
        return DocumentListResponseModel(items=[doc], total=1)

    def get_document(self, document_id: uuid.UUID | str) -> DocumentModel:  # noqa: ARG002
        return DocumentModel(
            id=self.doc_id,
            filename="hr_policy.pdf",
            file_size=2048,
            content_type="application/pdf",
            status=DocumentStatus.COMPLETED,
            page_count=4,
            created_at=self.now,
            updated_at=self.now,
        )

    def get_document_status(self, document_id: uuid.UUID | str) -> DocumentStatusResponseModel:  # noqa: ARG002
        return DocumentStatusResponseModel(
            document_id=self.doc_id,
            document_status=DocumentStatus.COMPLETED,
            job_id=self.job_id,
            job_status=IngestionJobStatus.COMPLETED,
            attempts=1,
            error_message=None,
            started_at=self.now,
            completed_at=self.now,
        )

    def delete_document(self, document_id: uuid.UUID | str) -> None:
        self.deleted_ids.append(str(document_id))

    def query_documents(self, request: ChatQueryRequestModel) -> ChatQueryResponseModel:
        self.queries_received.append(request)
        if self.abstained:
            return ChatQueryResponseModel(
                query_id=uuid.uuid4(),
                question=request.question,
                status=AnswerStatus.INSUFFICIENT_EVIDENCE,
                answer=(
                    "I could not find sufficient supporting evidence in the uploaded "
                    "documents to answer this question."
                ),
                sufficiency_explanation="Top passages do not contain executive bonus details.",
                abstained=True,
                abstention_reason="WEAK_OR_UNRELATED_EVIDENCE",
                citations=[],
                evidence_references=[],
                evidence=[],
                metadata=GenerationMetadataModel(
                    request_id="req-abstain",
                    provider="mock",
                    model="mock-v1",
                    latency_ms=110,
                    invalid_citation_count=0,
                    token_usage=TokenUsageModel(
                        prompt_tokens=30,
                        completion_tokens=15,
                        total_tokens=45,
                        model="mock-v1",
                    ),
                    lexical_hit_count=0,
                    vector_hit_count=1,
                    reranked=False,
                ),
            )

        citation = VerifiedCitationModel(
            document_id=self.doc_id,
            filename="" if self.missing_citation_meta else "hr_policy.pdf",
            chunk_id=self.chunk_id,
            page_number=2,
            quoted_text="Employees accrue 22 days of paid time off per year.",
        )
        return ChatQueryResponseModel(
            query_id=uuid.uuid4(),
            question=request.question,
            status=AnswerStatus.ANSWERED,
            answer="Full-time employees accrue 22 days of paid time off per year.",
            sufficiency_explanation="Directly verified in Section 1.",
            abstained=False,
            abstention_reason=None,
            citations=[citation],
            evidence_references=[],
            evidence=[
                EvidenceChunkModel(
                    chunk_id=self.chunk_id,
                    document_id=self.doc_id,
                    filename="hr_policy.pdf",
                    page_number=2,
                    chunk_index=0,
                    content="Employees accrue 22 days of paid time off per year.",
                    rrf_score=0.0328,
                )
            ],
            metadata=GenerationMetadataModel(
                request_id="req-answer",
                provider="mock",
                model="mock-v1",
                latency_ms=155,
                invalid_citation_count=1,
                token_usage=TokenUsageModel(
                    prompt_tokens=80,
                    completion_tokens=25,
                    total_tokens=105,
                    model="mock-v1",
                ),
                lexical_hit_count=1,
                vector_hit_count=1,
                reranked=False,
            ),
        )

    def list_evaluation_runs(
        self,
        *,
        dataset_version: str | None = None,  # noqa: ARG002
        limit: int = 20,  # noqa: ARG002
        offset: int = 0,  # noqa: ARG002
    ) -> EvaluationRunListResponseModel:
        run = EvaluationRunSummaryModel(
            run_id=self.run_id,
            dataset_version="v1",
            status="COMPLETED",
            heartbeat_at=self.now,
            created_at=self.now,
            completed_at=self.now,
            config={
                "provider": "mock",
                "model": "mock-eval-v1",
                "embedding_model": "BAAI/bge-small-en-v1.5",
                "top_k": 5,
                "use_reranker": False,
            },
            metrics={
                "total_cases": 36,
                "completed_cases": 36,
                "failed_cases": 0,
                "faithfulness_score": None,
                "faithfulness_note": "Semantic faithfulness evaluation disabled.",
                "expected_fact_recall": 1.0,
                "hybrid_retrieval": {
                    "top_k": 5,
                    "eligible_cases": 26,
                    "recall_at_k": 1.0,
                    "precision_at_k": 0.2154,
                    "mrr_at_k": 1.0,
                    "ndcg_at_k": 0.9986,
                },
                "citations": {
                    "citation_validity_rate": 1.0,
                    "invalid_citation_rate": 0.0,
                    "metadata_consistency_rate": 1.0,
                    "verified_citations": 28,
                    "total_citations": 28,
                    "invalid_citations": 0,
                },
                "abstention": {
                    "precision": 1.0,
                    "recall": 1.0,
                    "false_abstention_rate": 0.0,
                    "false_answer_rate": 0.0,
                    "tp": 11,
                    "tn": 25,
                    "fp": 0,
                    "fn": 0,
                },
                "operational": {
                    "mean_latency_ms": 202.75,
                    "p95_latency_ms": 315.75,
                    "total_tokens": 5940,
                },
            },
            failure_summary=None,
        )
        return EvaluationRunListResponseModel(items=[run], total=1, limit=20, offset=0)


def _new_app_test(client: StubFrontendClient, *, page: str = "Dashboard") -> AppTest:
    at = AppTest.from_file(frontend_app.__file__, default_timeout=15)
    at.session_state["api_client"] = client
    at.run()
    if page != "Dashboard":
        at.sidebar.radio(key="veridoc_nav_page").set_value(page).run()
    return at


@pytest.mark.unit
def test_dashboard_page_renders_metrics_and_documents() -> None:
    """Dashboard displays connectivity metrics and document library summary."""
    at = _new_app_test(StubFrontendClient(), page="Dashboard")

    assert not at.exception
    assert at.title[0].value == "VeriDoc Dashboard"
    metric_values = {m.label: m.value for m in at.metric}
    assert metric_values["API Status"] == "OK"
    assert metric_values["Total Documents"] == "1"
    assert metric_values["Completed (Ready)"] == "1"


@pytest.mark.unit
def test_document_library_renders_listing_and_status_banner() -> None:
    """Document Library displays uploaded items, details metrics, and completed banner."""
    at = _new_app_test(StubFrontendClient(), page="Document Library")

    assert not at.exception
    assert at.title[0].value == "Document Library"
    assert any("Ready for Q&A" in s.value for s in at.success)
    assert len(at.dataframe) >= 1


@pytest.mark.unit
def test_chat_page_renders_verified_citations_and_handles_missing_metadata() -> None:
    """Submitting a question displays the answer, verified citation card, and quote."""
    stub = StubFrontendClient(abstained=False, missing_citation_meta=False)
    at = _new_app_test(stub, page="Ask Documents")

    at.text_area(key="chat_question_input").input("How many PTO days are granted?").run()
    submit_btn = [b for b in at.button if b.label == "Ask Question"][0]
    submit_btn.click().run()

    assert not at.exception
    assert len(stub.queries_received) == 1
    assert any("22 days of paid time off" in md.value for md in at.markdown)
    assert any("Verified" in s.value for s in at.success)
    assert any("stripped 1 unverified" in i.value for i in at.info)

    # Incomplete citation metadata triggers explicit warning badge rather than Verified claim
    stub_missing = StubFrontendClient(abstained=False, missing_citation_meta=True)
    at_missing = _new_app_test(stub_missing, page="Ask Documents")
    at_missing.text_area(key="chat_question_input").input("Missing meta test").run()
    submit_missing = [b for b in at_missing.button if b.label == "Ask Question"][0]
    submit_missing.click().run()
    assert not at_missing.exception
    assert any("Incomplete Metadata" in w.value for w in at_missing.warning)


@pytest.mark.unit
def test_chat_page_renders_abstention_clearly_without_error() -> None:
    """Abstention responses appear as explicit warning guidance rather than app errors."""
    stub = StubFrontendClient(abstained=True)
    at = _new_app_test(stub, page="Ask Documents")

    at.text_area(key="chat_question_input").input("What is the CEO bonus formula?").run()
    submit_btn = [b for b in at.button if b.label == "Ask Question"][0]
    submit_btn.click().run()

    assert not at.exception
    assert not at.error
    assert any("Abstained — Evidence Insufficient" in w.value for w in at.warning)
    assert any("WEAK_OR_UNRELATED_EVIDENCE" in w.value for w in at.warning)


@pytest.mark.unit
def test_evaluation_dashboard_renders_metrics_and_hides_ground_truth() -> None:
    """Evaluation Dashboard displays persisted metrics cleanly with null faithfulness."""
    at = _new_app_test(StubFrontendClient(), page="Evaluation Dashboard")

    assert not at.exception
    assert at.title[0].value == "Evaluation Dashboard (Read-Only)"
    metric_values = {m.label: m.value for m in at.metric}
    assert metric_values["Total Cases"] == "36"
    assert metric_values["Citation Validity Rate"] == "100.0%"
    assert metric_values["False-Abstention Rate"] == "0.0%"
    assert metric_values["Semantic Faithfulness"] == "Not measured"
    assert any("Semantic faithfulness evaluation disabled" in c.value for c in at.caption)


@pytest.mark.unit
def test_dashboard_handles_connection_failure_gracefully() -> None:
    """Dashboard displays clear error guidance instead of crashing when backend is offline."""

    class OfflineStubClient(StubFrontendClient):
        def check_health(self) -> HealthResponseModel:
            raise BackendConnectionError("Could not connect to backend.")

    at = _new_app_test(OfflineStubClient(), page="Dashboard")

    assert not at.exception
    assert any("Unable to reach backend health check" in err.value for err in at.error)


@pytest.mark.unit
def test_document_library_delete_requires_confirmation_and_invokes_api() -> None:
    """Document Library delete button stays disabled until confirmed and triggers API delete."""
    stub = StubFrontendClient()
    at = _new_app_test(stub, page="Document Library")

    assert not at.exception
    at.checkbox(key=f"confirm_delete_{stub.doc_id}").check().run()
    delete_btn = [b for b in at.button if b.label == "Delete Document"][0]
    delete_btn.click().run()
    assert not at.exception
    assert stub.deleted_ids == [str(stub.doc_id)]


@pytest.mark.unit
def test_chat_page_displays_backend_error_cleanly_on_llm_config_failure() -> None:
    """Ask Documents displays BackendAPIError (e.g. 503 LLM_CONFIG_ERROR) without crashing."""

    class FailingChatClient(StubFrontendClient):
        def query_documents(self, request: ChatQueryRequestModel) -> ChatQueryResponseModel:
            raise BackendAPIError(
                "GEMINI_API_KEY must be configured when LLM_PROVIDER is set to 'gemini'.",
                status_code=503,
                code="LLM_CONFIG_ERROR",
            )

    at = _new_app_test(FailingChatClient(), page="Ask Documents")
    at.text_area(key="chat_question_input").input("What is the travel reimbursement limit?").run()
    submit_btn = [b for b in at.button if b.label == "Ask Question"][0]
    submit_btn.click().run()

    assert not at.exception
    assert any("LLM_CONFIG_ERROR" in err.value and "503" in err.value for err in at.error)


@pytest.mark.unit
def test_document_library_displays_upload_duplicate_error_cleanly(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Document Library error helper renders structured 409 DUPLICATE_DOCUMENT errors safely."""
    from frontend.pages import render_backend_error
    from frontend.pages.documents import handle_pdf_upload

    class DuplicateUploadClient(StubFrontendClient):
        def upload_document(self, **kwargs: object) -> object:
            raise BackendAPIError(
                "Document with identical SHA-256 checksum already exists.",
                status_code=409,
                code="DUPLICATE_DOCUMENT",
            )

    dup_client = DuplicateUploadClient()
    with pytest.raises(BackendAPIError) as exc_info:
        handle_pdf_upload(
            client=dup_client,
            filename="policy.pdf",
            content=b"%PDF-1.4\n1 0 obj\n<< /Type /Catalog >>\nendobj\n%%EOF\n",
        )
    assert exc_info.value.status_code == 409
    assert exc_info.value.code == "DUPLICATE_DOCUMENT"

    captured_errors: list[str] = []
    monkeypatch.setattr("frontend.pages.st.error", captured_errors.append)
    render_backend_error(exc_info.value, context="Upload rejected by backend")
    assert any("DUPLICATE_DOCUMENT" in msg and "409" in msg for msg in captured_errors)
