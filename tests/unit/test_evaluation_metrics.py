"""Unit tests with hand-calculated ground truth for all evaluation metrics and quality gates."""

from __future__ import annotations

import math
from uuid import uuid4

import pytest
from app.core.constants import CitationVerificationStatus
from app.evaluation.dataset import AnchorSpec
from app.evaluation.gates import (
    QualityGateThresholds,
    compare_evaluation_runs,
    evaluate_quality_gates,
)
from app.evaluation.metrics import (
    CategoryBreakdown,
    EvaluationMetricsSummary,
    RetrievalCandidate,
    aggregate_citation_metrics,
    aggregate_operational_stats,
    aggregate_retrieval_mode,
    compute_abstention_metrics,
    compute_case_citation_stats,
    compute_case_retrieval_metrics,
    compute_expected_fact_recall,
    from_retrieved_chunk,
)
from app.retrieval.models import RetrievedChunk
from app.schemas.chat import VerifiedCitationResponse
from app.services.citation_service import (
    CitationVerificationReport,
    RejectedCitationDetail,
    VerifiedCitation,
)


def _anchor(
    anchor_id: str,
    *,
    doc_key: str = "doc_a",
    page_number: int = 1,
    quote: str = "Exact policy sentence here.",
    grade: int = 2,
) -> AnchorSpec:
    return AnchorSpec(
        anchor_id=anchor_id,
        doc_key=doc_key,
        page_number=page_number,
        quote_substring=quote,
        relevance_grade=grade,
    )


def _candidate(
    chunk_id: str,
    *,
    doc_key: str = "doc_a",
    page_number: int = 1,
    content: str = "Irrelevant filler passage.",
) -> RetrievalCandidate:
    return RetrievalCandidate(
        chunk_id=chunk_id,
        doc_key=doc_key,
        page_number=page_number,
        content=content,
        score=0.9,
    )


@pytest.mark.unit
def test_precision_at_k_uses_fixed_k_denominator_when_fewer_results_returned() -> None:
    """Retrieving 1 relevant chunk out of K=5 must yield Precision@5 = 1/5 = 0.2, not 1.0."""
    anchors = [_anchor("a1", quote="Employees get 22 PTO days.")]
    candidates = [
        _candidate("c1", content="Employees get 22 PTO days."),
        _candidate("c2", content="Unrelated administrative note."),
    ]
    metrics = compute_case_retrieval_metrics(candidates=candidates, relevant_anchors=anchors, k=5)

    assert metrics.recall_at_k == pytest.approx(1.0)
    assert metrics.precision_at_k == pytest.approx(0.2)
    assert metrics.mrr_at_k == pytest.approx(1.0)
    assert metrics.ndcg_at_k == pytest.approx(1.0)
    assert metrics.hit_rate_at_k == pytest.approx(1.0)


@pytest.mark.unit
def test_hit_rate_and_latency_aggregation() -> None:
    """HitRate@K returns 1.0 on hit, 0.0 on miss, None on zero anchors, and aggregates latency."""
    hit = compute_case_retrieval_metrics(
        candidates=[_candidate("c1", content="Target answer sentence.")],
        relevant_anchors=[_anchor("a1", quote="Target answer sentence.")],
        k=5,
    )
    miss = compute_case_retrieval_metrics(
        candidates=[_candidate("c2", content="Completely unrelated note.")],
        relevant_anchors=[_anchor("a2", quote="Expected missing phrase.")],
        k=5,
    )
    assert hit.hit_rate_at_k == 1.0
    assert miss.hit_rate_at_k == 0.0

    agg = aggregate_retrieval_mode(
        [hit, miss],
        k=5,
        latencies_ms=[10.0, 30.0],
        rerank_latencies_ms=[5.0, 15.0],
        candidate_counts=[10, 20],
    )
    assert agg.hit_rate_at_k == pytest.approx(0.5)
    assert agg.mean_latency_ms == pytest.approx(20.0)
    assert agg.p95_latency_ms is not None
    assert agg.mean_rerank_latency_ms == pytest.approx(10.0)
    assert agg.mean_candidate_count == pytest.approx(15.0)


@pytest.mark.unit
def test_duplicate_chunk_ids_and_overlapping_anchors_do_not_double_credit_ndcg() -> None:
    """Duplicate chunk_ids are stripped; overlapping chunks cannot gain duplicate nDCG credit."""
    anchors = [
        _anchor("a1", page_number=1, quote="Primary rule 9 days", grade=2),
        _anchor("a2", page_number=2, quote="Secondary context 5 days", grade=1),
    ]
    # Rank 1: irrelevant
    # Duplicate c_dup ignored
    # Rank 2: matches a2 (grade 1 -> gain=1)
    # Rank 3: matches a2 again (already credited! gain=0)
    # Rank 4: matches a1 (grade 2 -> gain=3)
    candidates = [
        _candidate("c_irrel", page_number=3, content="Filler"),
        _candidate("c_irrel", page_number=3, content="Filler duplicate"),
        _candidate("c_sec_1", page_number=2, content="Secondary context 5 days."),
        _candidate("c_sec_overlap", page_number=2, content="Overlap Secondary context 5 days."),
        _candidate("c_prim", page_number=1, content="Primary rule 9 days."),
    ]
    metrics = compute_case_retrieval_metrics(candidates=candidates, relevant_anchors=anchors, k=5)

    # Deduped top-5 slots: [c_irrel, c_sec_1, c_sec_overlap, c_prim] -> 3 relevant slots / 5 = 0.6
    # Wait: c_sec_overlap still matched a relevant anchor as a distinct chunk slot, while nDCG
    # must NOT re-credit anchor a2!
    expected_dcg = (1.0 / math.log2(2 + 1)) + (3.0 / math.log2(4 + 1))
    expected_idcg = (3.0 / math.log2(1 + 1)) + (1.0 / math.log2(2 + 1))
    expected_ndcg = expected_dcg / expected_idcg

    assert metrics.recall_at_k == pytest.approx(1.0)
    assert metrics.precision_at_k == pytest.approx(0.6)
    assert metrics.mrr_at_k == pytest.approx(0.5)
    assert metrics.ndcg_at_k == pytest.approx(expected_ndcg, abs=1e-6)


@pytest.mark.unit
def test_zero_relevant_anchor_cases_return_none_and_are_excluded_from_means() -> None:
    """Cases with zero ground-truth anchors yield None and do not skew aggregate means."""
    zero_case = compute_case_retrieval_metrics(
        candidates=[_candidate("c1", content="Random chunk")],
        relevant_anchors=[],
        k=5,
    )
    assert zero_case.recall_at_k is None
    assert zero_case.precision_at_k is None
    assert zero_case.mrr_at_k is None
    assert zero_case.ndcg_at_k is None

    empty_agg = aggregate_retrieval_mode([zero_case], k=5)
    assert empty_agg.eligible_cases == 0
    assert empty_agg.recall_at_k is None
    assert empty_agg.ndcg_at_k is None

    scored_case = compute_case_retrieval_metrics(
        candidates=[_candidate("c1", content="Target policy text.")],
        relevant_anchors=[_anchor("a1", quote="Target policy text.")],
        k=5,
    )
    mixed_agg = aggregate_retrieval_mode([zero_case, scored_case], k=5)
    assert mixed_agg.eligible_cases == 1
    assert mixed_agg.recall_at_k == pytest.approx(1.0)


@pytest.mark.unit
def test_citation_metrics_enforce_one_credit_per_citation_and_null_zero_denominators() -> None:
    """Citation precision cannot exceed 1.0 even when 1 citation spans multiple anchors."""
    doc_id = uuid4()
    chunk_id = uuid4()
    anchors = [
        _anchor("a1", doc_key="doc_a", page_number=1, quote="Meals cap 75 USD"),
        _anchor("a2", doc_key="doc_a", page_number=1, quote="Hotel cap 280 USD"),
    ]
    returned = [
        VerifiedCitationResponse(
            document_id=doc_id,
            filename="doc_a.pdf",
            chunk_id=chunk_id,
            page_number=1,
            quoted_text="Meals cap 75 USD and Hotel cap 280 USD",
        )
    ]
    report = CitationVerificationReport(
        verified_citations=(
            VerifiedCitation(
                document_id=doc_id,
                chunk_id=chunk_id,
                filename="doc_a.pdf",
                page_number=1,
                quoted_text="Meals cap 75 USD and Hotel cap 280 USD",
            ),
        ),
        rejected_citations=(
            RejectedCitationDetail(
                document_id=str(doc_id),
                chunk_id=str(chunk_id),
                status=CitationVerificationStatus.QUOTE_MISMATCH,
                reason="Altered wording",
            ),
        ),
        total_submitted=2,
        valid_count=1,
        invalid_count=1,
    )
    stats = compute_case_citation_stats(
        returned_citations=returned,
        verification_report=report,
        relevant_anchors=anchors,
        expected_abstain=False,
        filename_to_doc_key={"doc_a.pdf": "doc_a"},
    )
    # 1 returned citation matching 2 anchors gets 1 credit for precision, 2 anchors covered!
    assert stats.relevant_verified_credits == 1
    assert stats.covered_anchor_ids == ["a1", "a2"]
    assert stats.metadata_consistent_count == 2  # VALID + QUOTE_MISMATCH

    agg = aggregate_citation_metrics([stats])
    assert agg.citation_validity_rate == pytest.approx(0.5)
    assert agg.invalid_citation_rate == pytest.approx(0.5)
    assert agg.metadata_consistency_rate == pytest.approx(1.0)
    assert agg.citation_precision == pytest.approx(0.5)
    assert agg.citation_coverage == pytest.approx(1.0)

    empty_agg = aggregate_citation_metrics([])
    assert empty_agg.citation_validity_rate is None
    assert empty_agg.citation_coverage is None


@pytest.mark.unit
def test_abstention_confusion_matrix_and_expected_fact_recall() -> None:
    """Confusion matrix computes TP/FP/FN/TN, P/R/F1, and explicit false rates cleanly."""
    # (expected_abstain, actual_abstain)
    outcomes = [
        (True, True),  # TP
        (True, True),  # TP
        (True, False),  # FN (false answer)
        (False, True),  # FP (false abstention)
        (False, False),  # TN
        (False, False),  # TN
    ]
    cm = compute_abstention_metrics(outcomes)
    assert (cm.tp, cm.fp, cm.fn, cm.tn) == (2, 1, 1, 2)
    assert cm.precision == pytest.approx(2 / 3)
    assert cm.recall == pytest.approx(2 / 3)
    assert cm.f1 == pytest.approx(2 / 3)
    assert cm.false_abstention_rate == pytest.approx(1 / 3)
    assert cm.false_answer_rate == pytest.approx(1 / 3)

    # Abstained answer gets 0 expected fact credit even if words appear in error text.
    assert compute_expected_fact_recall(
        expected_facts=["22 days"],
        answer="Insufficient evidence about 22 days.",
        abstained=True,
        expected_abstain=False,
    ) == (0, 1, 0.0)

    assert compute_expected_fact_recall(
        expected_facts=["22 days", "March 31"],
        answer="Employees receive 22 Days per calendar year.",
        abstained=False,
        expected_abstain=False,
    ) == (1, 2, 0.5)


@pytest.mark.unit
def test_quality_gates_and_run_comparison() -> None:
    """Quality gates fail deterministically on violations and comparison flags regressions."""
    good_summary = EvaluationMetricsSummary(
        top_k=5,
        total_cases=10,
        completed_cases=10,
        failed_cases=0,
        lexical_retrieval=aggregate_retrieval_mode([], k=5).model_copy(
            update={"eligible_cases": 5, "recall_at_k": 0.9}
        ),
        semantic_retrieval=aggregate_retrieval_mode([], k=5).model_copy(
            update={"eligible_cases": 5, "recall_at_k": 0.9}
        ),
        hybrid_retrieval=aggregate_retrieval_mode([], k=5).model_copy(
            update={
                "eligible_cases": 5,
                "recall_at_k": 0.95,
                "precision_at_k": 0.5,
                "mrr_at_k": 0.9,
                "ndcg_at_k": 0.92,
            }
        ),
        citations=aggregate_citation_metrics([]).model_copy(
            update={
                "total_citations": 5,
                "verified_citations": 5,
                "invalid_citations": 0,
                "citation_validity_rate": 1.0,
                "invalid_citation_rate": 0.0,
                "citation_coverage": 0.9,
            }
        ),
        abstention=compute_abstention_metrics([(True, True), (False, False)]),
        expected_fact_recall=0.95,
        faithfulness_score=None,
        operational=aggregate_operational_stats(
            latencies_ms=[10, 20, 30],
            prompt_tokens=[100],
            completion_tokens=[40],
            total_tokens=[140],
            failed_cases=0,
        ),
        by_category={
            "answerable": CategoryBreakdown(
                category="answerable",
                total_cases=1,
                completed_cases=1,
                failed_cases=0,
                hybrid_retrieval=aggregate_retrieval_mode([], k=5),
                citations=aggregate_citation_metrics([]),
                abstention=compute_abstention_metrics([(False, False)]),
            )
        },
    )

    gate_pass = evaluate_quality_gates(good_summary, QualityGateThresholds())
    assert gate_pass.passed is True

    regressed = good_summary.model_copy(
        update={
            "hybrid_retrieval": good_summary.hybrid_retrieval.model_copy(
                update={"recall_at_k": 0.70}
            )
        }
    )
    gate_fail = evaluate_quality_gates(regressed, QualityGateThresholds())
    assert gate_fail.passed is False

    comparison = compare_evaluation_runs(
        baseline_run_id="run-base",
        baseline=good_summary,
        current=regressed,
        regression_tolerance=0.02,
    )
    assert comparison.has_regressions is True
    recall_delta = next(d for d in comparison.deltas if d.metric_name == "hybrid.recall_at_k")
    assert recall_delta.delta == pytest.approx(-0.25)
    assert recall_delta.regressed is True


@pytest.mark.unit
def test_from_retrieved_chunk_maps_rrf_and_rerank_scores() -> None:
    """from_retrieved_chunk maps RetrievedChunk fields without referencing removed attributes."""
    doc_id = uuid4()
    chunk_id = uuid4()
    rrf_chunk = RetrievedChunk(
        chunk_id=chunk_id,
        document_id=doc_id,
        filename="policy.pdf",
        content="Employees receive 20 PTO days.",
        page_number=2,
        chunk_index=1,
        token_count=5,
        rrf_score=0.0325,
        lexical_rank=1,
        vector_rank=2,
    )
    candidate = from_retrieved_chunk(
        rrf_chunk,
        filename_to_doc_key={"policy.pdf": "hr_policy"},
        rank=1,
    )
    assert candidate.chunk_id == str(chunk_id)
    assert candidate.doc_key == "hr_policy"
    assert candidate.page_number == 2
    assert candidate.content == rrf_chunk.content
    assert candidate.score == pytest.approx(0.0325)
    assert candidate.rank == 1

    reranked_chunk = RetrievedChunk(
        chunk_id=chunk_id,
        document_id=doc_id,
        filename="unmapped.pdf",
        content="Employees receive 20 PTO days.",
        page_number=2,
        chunk_index=1,
        token_count=5,
        rrf_score=0.0325,
        rerank_score=0.91,
    )
    reranked_candidate = from_retrieved_chunk(
        reranked_chunk,
        filename_to_doc_key={"policy.pdf": "hr_policy"},
    )
    assert reranked_candidate.doc_key == "unmapped.pdf"
    assert reranked_candidate.score == pytest.approx(0.91)
    assert reranked_candidate.rank is None
