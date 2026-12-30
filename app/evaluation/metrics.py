"""Deterministic IR, citation, abstention, lexical fact, and operational metrics."""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass
from typing import TYPE_CHECKING

from pydantic import BaseModel, Field

from app.core.constants import CitationVerificationStatus
from app.evaluation.dataset import AnchorSpec, EvalCategory, normalize_eval_text
from app.retrieval.models import RetrievedChunk
from app.schemas.chat import VerifiedCitationResponse

if TYPE_CHECKING:
    from app.services.citation_service import CitationVerificationReport


@dataclass(frozen=True, slots=True)
class RetrievalCandidate:
    """Normalized retrieval hit used for deterministic IR metric calculation."""

    chunk_id: str
    doc_key: str
    page_number: int
    content: str
    score: float = 0.0
    rank: int | None = None


def from_retrieved_chunk(
    chunk: RetrievedChunk,
    *,
    filename_to_doc_key: dict[str, str],
    rank: int | None = None,
) -> RetrievalCandidate:
    """Convert an application RetrievedChunk into a stable RetrievalCandidate."""
    doc_key = filename_to_doc_key.get(chunk.filename, chunk.filename)
    score = chunk.rerank_score if chunk.rerank_score is not None else chunk.rrf_score
    return RetrievalCandidate(
        chunk_id=str(chunk.chunk_id),
        doc_key=doc_key,
        page_number=chunk.page_number,
        content=chunk.content,
        score=score,
        rank=rank,
    )


def match_anchors_for_candidate(
    candidate: RetrievalCandidate,
    relevant_anchors: Sequence[AnchorSpec],
) -> list[AnchorSpec]:
    """Return all ground-truth anchors matched by a retrieved chunk."""
    normalized_content = normalize_eval_text(candidate.content)
    matched: list[AnchorSpec] = []
    for anchor in relevant_anchors:
        if candidate.doc_key != anchor.doc_key or candidate.page_number != anchor.page_number:
            continue
        if normalize_eval_text(anchor.quote_substring) in normalized_content:
            matched.append(anchor)
    return matched


class CaseRetrievalMetrics(BaseModel):
    """Per-case retrieval metric breakdown for one retriever mode (lexical/semantic/hybrid)."""

    recall_at_k: float | None = None
    precision_at_k: float | None = None
    mrr_at_k: float | None = None
    ndcg_at_k: float | None = None
    hit_rate_at_k: float | None = None
    relevant_anchor_count: int = Field(ge=0)
    matched_anchor_ids: list[str] = Field(default_factory=list)
    retrieved_count: int = Field(ge=0)


def compute_case_retrieval_metrics(
    *,
    candidates: Sequence[RetrievalCandidate],
    relevant_anchors: Sequence[AnchorSpec],
    k: int,
) -> CaseRetrievalMetrics:
    """Compute deduplicated Recall@K, fixed-slot Precision@K, MRR@K, and graded nDCG@K.

    Rules:
    - If `relevant_anchors` is empty (`|A| == 0`), IR metrics return `None` (excluded from means).
    - Candidates are deduplicated by `chunk_id` preserving earliest rank.
    - Precision@K always divides by fixed `k` even when fewer than `k` candidates were returned.
    - Graded nDCG@K deduplicates discovered anchors across ranks so an overlapping duplicate
      chunk re-matching an already credited anchor contributes 0 incremental gain.
    """
    if k < 1:
        raise ValueError("k must be >= 1.")

    deduped: list[RetrievalCandidate] = []
    seen_chunk_ids: set[str] = set()
    for candidate in candidates:
        if candidate.chunk_id in seen_chunk_ids:
            continue
        seen_chunk_ids.add(candidate.chunk_id)
        deduped.append(candidate)
        if len(deduped) >= k:
            break

    if not relevant_anchors:
        return CaseRetrievalMetrics(
            recall_at_k=None,
            precision_at_k=None,
            mrr_at_k=None,
            ndcg_at_k=None,
            hit_rate_at_k=None,
            relevant_anchor_count=0,
            matched_anchor_ids=[],
            retrieved_count=len(deduped),
        )

    credited_anchor_ids: set[str] = set()
    matched_anchor_ids_ordered: list[str] = []
    relevant_slot_count = 0
    first_relevant_rank: int | None = None
    dcg = 0.0

    for rank_idx, candidate in enumerate(deduped, start=1):
        slot_matches = match_anchors_for_candidate(candidate, relevant_anchors)
        if slot_matches:
            relevant_slot_count += 1
            if first_relevant_rank is None:
                first_relevant_rank = rank_idx

        newly_discovered = [
            anchor for anchor in slot_matches if anchor.anchor_id not in credited_anchor_ids
        ]
        if newly_discovered:
            for anchor in newly_discovered:
                credited_anchor_ids.add(anchor.anchor_id)
                matched_anchor_ids_ordered.append(anchor.anchor_id)
            slot_grade = max(anchor.relevance_grade for anchor in newly_discovered)
            gain = (2**slot_grade) - 1
            dcg += gain / math.log2(rank_idx + 1)

    ideal_grades = sorted(
        (anchor.relevance_grade for anchor in relevant_anchors),
        reverse=True,
    )[:k]
    idcg = sum(
        ((2**grade) - 1) / math.log2(rank_idx + 1)
        for rank_idx, grade in enumerate(ideal_grades, start=1)
    )

    recall = len(credited_anchor_ids) / len(relevant_anchors)
    precision = relevant_slot_count / k
    mrr = (1.0 / first_relevant_rank) if first_relevant_rank is not None else 0.0
    ndcg = (dcg / idcg) if idcg > 0.0 else 0.0
    hit_rate = 1.0 if first_relevant_rank is not None else 0.0

    return CaseRetrievalMetrics(
        recall_at_k=round(recall, 6),
        precision_at_k=round(precision, 6),
        mrr_at_k=round(mrr, 6),
        ndcg_at_k=round(min(ndcg, 1.0), 6),
        hit_rate_at_k=hit_rate,
        relevant_anchor_count=len(relevant_anchors),
        matched_anchor_ids=matched_anchor_ids_ordered,
        retrieved_count=len(deduped),
    )


class RetrievalModeSummary(BaseModel):
    """Aggregate IR metrics for a single retrieval mode across eligible cases."""

    top_k: int = Field(ge=1)
    eligible_cases: int = Field(ge=0)
    recall_at_k: float | None = None
    precision_at_k: float | None = None
    mrr_at_k: float | None = None
    ndcg_at_k: float | None = None
    hit_rate_at_k: float | None = None
    mean_latency_ms: float | None = None
    p95_latency_ms: float | None = None
    mean_rerank_latency_ms: float | None = None
    mean_candidate_count: float | None = None


def aggregate_retrieval_mode(
    case_metrics: Sequence[CaseRetrievalMetrics],
    *,
    k: int,
    latencies_ms: Sequence[float] | None = None,
    rerank_latencies_ms: Sequence[float] | None = None,
    candidate_counts: Sequence[int] | None = None,
) -> RetrievalModeSummary:
    """Compute macro-averaged IR metrics excluding cases with zero relevant anchors."""
    eligible = [m for m in case_metrics if m.relevant_anchor_count > 0]
    if not eligible:
        return RetrievalModeSummary(top_k=k, eligible_cases=0)

    count = len(eligible)
    mean_lat = round(sum(latencies_ms) / len(latencies_ms), 3) if latencies_ms else None
    p95_lat: float | None = None
    if latencies_ms:
        sorted_lat = sorted(latencies_ms)
        idx = (len(sorted_lat) - 1) * 0.95
        lo = math.floor(idx)
        hi = math.ceil(idx)
        w = idx - lo
        p95_lat = round(
            float(sorted_lat[lo]) * (1.0 - w) + float(sorted_lat[hi]) * w,
            3,
        )
    mean_rerank = (
        round(sum(rerank_latencies_ms) / len(rerank_latencies_ms), 3)
        if rerank_latencies_ms
        else None
    )
    mean_candidates = (
        round(sum(candidate_counts) / len(candidate_counts), 2) if candidate_counts else None
    )
    return RetrievalModeSummary(
        top_k=k,
        eligible_cases=count,
        recall_at_k=round(sum(m.recall_at_k or 0.0 for m in eligible) / count, 6),
        precision_at_k=round(sum(m.precision_at_k or 0.0 for m in eligible) / count, 6),
        mrr_at_k=round(sum(m.mrr_at_k or 0.0 for m in eligible) / count, 6),
        ndcg_at_k=round(sum(m.ndcg_at_k or 0.0 for m in eligible) / count, 6),
        hit_rate_at_k=round(
            sum(
                m.hit_rate_at_k
                if m.hit_rate_at_k is not None
                else (1.0 if (m.mrr_at_k or 0.0) > 0.0 else 0.0)
                for m in eligible
            )
            / count,
            6,
        ),
        mean_latency_ms=mean_lat,
        p95_latency_ms=p95_lat,
        mean_rerank_latency_ms=mean_rerank,
        mean_candidate_count=mean_candidates,
    )


class CaseCitationStats(BaseModel):
    """Per-case citation verification and anchor coverage counts."""

    returned_count: int = Field(ge=0)
    verified_count: int = Field(ge=0)
    invalid_count: int = Field(ge=0)
    metadata_consistent_count: int = Field(ge=0)
    relevant_verified_credits: int = Field(ge=0)
    covered_anchor_ids: list[str] = Field(default_factory=list)
    total_expected_anchors: int = Field(ge=0)


def compute_case_citation_stats(
    *,
    returned_citations: Sequence[VerifiedCitationResponse],
    verification_report: CitationVerificationReport | None = None,
    invalid_count: int = 0,
    relevant_anchors: Sequence[AnchorSpec],
    expected_abstain: bool,
    filename_to_doc_key: dict[str, str],
) -> CaseCitationStats:
    """Compute deterministic citation verification and 1-credit-per-citation metrics.

    Each verified citation returned receives at most 1 credit toward citation precision
    (1 if it is deterministically verified and matches >= 1 ground-truth anchor, else 0).
    """
    if verification_report is not None:
        quote_mismatch_count = sum(
            1
            for rejected in verification_report.rejected_citations
            if rejected.status == CitationVerificationStatus.QUOTE_MISMATCH
        )
        returned_total = verification_report.total_submitted
        verified_total = verification_report.valid_count
        invalid_total = verification_report.invalid_count
        metadata_consistent_total = verification_report.valid_count + quote_mismatch_count
    else:
        verified_total = len(returned_citations)
        invalid_total = max(0, invalid_count)
        returned_total = verified_total + invalid_total
        metadata_consistent_total = verified_total

    covered_anchor_ids: set[str] = set()
    relevant_verified_credits = 0

    for citation in returned_citations:
        doc_key = filename_to_doc_key.get(citation.filename, citation.filename)
        matched_any_anchor = False
        for anchor in relevant_anchors:
            if doc_key != anchor.doc_key or citation.page_number != anchor.page_number:
                continue
            normalized_quote = normalize_eval_text(citation.quoted_text)
            normalized_anchor = normalize_eval_text(anchor.quote_substring)
            if normalized_anchor in normalized_quote or normalized_quote in normalized_anchor:
                covered_anchor_ids.add(anchor.anchor_id)
                matched_any_anchor = True
        if matched_any_anchor:
            relevant_verified_credits += 1

    return CaseCitationStats(
        returned_count=returned_total,
        verified_count=verified_total,
        invalid_count=invalid_total,
        metadata_consistent_count=metadata_consistent_total,
        relevant_verified_credits=relevant_verified_credits,
        covered_anchor_ids=sorted(covered_anchor_ids),
        total_expected_anchors=0 if expected_abstain else len(relevant_anchors),
    )


class CitationMetricsSummary(BaseModel):
    """Aggregate deterministic citation verification metrics (None on zero denominator)."""

    total_citations: int = Field(ge=0)
    verified_citations: int = Field(ge=0)
    invalid_citations: int = Field(ge=0)
    metadata_consistent_citations: int = Field(ge=0)
    relevant_verified_credits: int = Field(ge=0)
    covered_expected_anchors: int = Field(ge=0)
    total_expected_anchors: int = Field(ge=0)
    citation_validity_rate: float | None = None
    invalid_citation_rate: float | None = None
    metadata_consistency_rate: float | None = None
    citation_precision: float | None = None
    citation_coverage: float | None = None


def aggregate_citation_metrics(
    stats_list: Sequence[CaseCitationStats],
) -> CitationMetricsSummary:
    """Aggregate citation rates across cases using explicit None for zero denominators."""
    total = sum(s.returned_count for s in stats_list)
    verified = sum(s.verified_count for s in stats_list)
    invalid = sum(s.invalid_count for s in stats_list)
    consistent = sum(s.metadata_consistent_count for s in stats_list)
    credits = sum(s.relevant_verified_credits for s in stats_list)
    covered = sum(len(s.covered_anchor_ids) for s in stats_list)
    expected = sum(s.total_expected_anchors for s in stats_list)

    return CitationMetricsSummary(
        total_citations=total,
        verified_citations=verified,
        invalid_citations=invalid,
        metadata_consistent_citations=consistent,
        relevant_verified_credits=credits,
        covered_expected_anchors=covered,
        total_expected_anchors=expected,
        citation_validity_rate=round(verified / total, 6) if total > 0 else None,
        invalid_citation_rate=round(invalid / total, 6) if total > 0 else None,
        metadata_consistency_rate=round(consistent / total, 6) if total > 0 else None,
        citation_precision=round(credits / total, 6) if total > 0 else None,
        citation_coverage=round(covered / expected, 6) if expected > 0 else None,
    )


class AbstentionConfusionMatrix(BaseModel):
    """Confusion matrix and precision/recall/F1 summary where abstain is positive class."""

    tp: int = Field(ge=0)
    fp: int = Field(ge=0)
    fn: int = Field(ge=0)
    tn: int = Field(ge=0)
    precision: float | None = None
    recall: float | None = None
    f1: float | None = None
    accuracy: float | None = None
    false_abstention_rate: float | None = None
    false_answer_rate: float | None = None


def compute_abstention_metrics(
    outcomes: Sequence[tuple[bool, bool]],
) -> AbstentionConfusionMatrix:
    """Compute abstention confusion matrix from `(expected_abstain, actual_abstain)` pairs."""
    tp = fp = fn = tn = 0
    for expected_abstain, actual_abstain in outcomes:
        if expected_abstain and actual_abstain:
            tp += 1
        elif not expected_abstain and actual_abstain:
            fp += 1
        elif expected_abstain and not actual_abstain:
            fn += 1
        else:
            tn += 1

    precision = (tp / (tp + fp)) if (tp + fp) > 0 else None
    recall = (tp / (tp + fn)) if (tp + fn) > 0 else None
    f1 = (
        (2 * precision * recall) / (precision + recall)
        if precision is not None and recall is not None and (precision + recall) > 0.0
        else None
    )
    total = tp + fp + fn + tn
    accuracy = ((tp + tn) / total) if total > 0 else None
    false_abstention_rate = (fp / (fp + tn)) if (fp + tn) > 0 else None
    false_answer_rate = (fn / (tp + fn)) if (tp + fn) > 0 else None

    return AbstentionConfusionMatrix(
        tp=tp,
        fp=fp,
        fn=fn,
        tn=tn,
        precision=round(precision, 6) if precision is not None else None,
        recall=round(recall, 6) if recall is not None else None,
        f1=round(f1, 6) if f1 is not None else None,
        accuracy=round(accuracy, 6) if accuracy is not None else None,
        false_abstention_rate=(
            round(false_abstention_rate, 6) if false_abstention_rate is not None else None
        ),
        false_answer_rate=(round(false_answer_rate, 6) if false_answer_rate is not None else None),
    )


def compute_expected_fact_recall(
    *,
    expected_facts: Sequence[str],
    answer: str,
    abstained: bool,
    expected_abstain: bool,
) -> tuple[int, int, float | None]:
    """Compute deterministic lexical fact coverage (matched_count, total_count, recall).

    Explicitly measures lexical presence of expected fact strings in non-abstained answers,
    NOT semantic faithfulness.
    """
    if expected_abstain or not expected_facts:
        return (0, 0, None)
    if abstained:
        return (0, len(expected_facts), 0.0)

    normalized_answer = normalize_eval_text(answer).lower()
    matched = sum(
        1 for fact in expected_facts if normalize_eval_text(fact).lower() in normalized_answer
    )
    total = len(expected_facts)
    return (matched, total, round(matched / total, 6))


class LatencyAndTokenSummary(BaseModel):
    """Operational latency percentile and token usage totals across evaluated cases."""

    completed_cases: int = Field(ge=0)
    failed_cases: int = Field(ge=0)
    p50_latency_ms: float | None = None
    p95_latency_ms: float | None = None
    mean_latency_ms: float | None = None
    total_prompt_tokens: int = Field(ge=0)
    total_completion_tokens: int = Field(ge=0)
    total_tokens: int = Field(ge=0)


def _percentile(sorted_values: Sequence[int], q: float) -> float:
    if not sorted_values:
        return 0.0
    if len(sorted_values) == 1:
        return float(sorted_values[0])
    idx = (len(sorted_values) - 1) * q
    low = math.floor(idx)
    high = math.ceil(idx)
    if low == high:
        return float(sorted_values[low])
    weight = idx - low
    return float(sorted_values[low]) * (1.0 - weight) + float(sorted_values[high]) * weight


def aggregate_operational_stats(
    *,
    latencies_ms: Sequence[int],
    prompt_tokens: Sequence[int],
    completion_tokens: Sequence[int],
    total_tokens: Sequence[int],
    failed_cases: int,
) -> LatencyAndTokenSummary:
    """Aggregate p50/p95 latency and token usage counters."""
    sorted_lat = sorted(latencies_ms)
    count = len(sorted_lat)
    return LatencyAndTokenSummary(
        completed_cases=count,
        failed_cases=failed_cases,
        p50_latency_ms=round(_percentile(sorted_lat, 0.50), 2) if count else None,
        p95_latency_ms=round(_percentile(sorted_lat, 0.95), 2) if count else None,
        mean_latency_ms=round(sum(sorted_lat) / count, 2) if count else None,
        total_prompt_tokens=sum(prompt_tokens),
        total_completion_tokens=sum(completion_tokens),
        total_tokens=sum(total_tokens),
    )


class CategoryBreakdown(BaseModel):
    """Per-category metrics slice (answerable, unanswerable, difficult_retrieval)."""

    category: EvalCategory
    total_cases: int = Field(ge=0)
    completed_cases: int = Field(ge=0)
    failed_cases: int = Field(ge=0)
    hybrid_retrieval: RetrievalModeSummary
    citations: CitationMetricsSummary
    abstention: AbstentionConfusionMatrix
    expected_fact_recall: float | None = None
    faithfulness_score: float | None = None


class EvaluationMetricsSummary(BaseModel):
    """Complete self-contained evaluation metrics payload persisted on evaluation_runs."""

    top_k: int = Field(ge=1)
    total_cases: int = Field(ge=0)
    completed_cases: int = Field(ge=0)
    failed_cases: int = Field(ge=0)
    lexical_retrieval: RetrievalModeSummary
    semantic_retrieval: RetrievalModeSummary
    hybrid_retrieval: RetrievalModeSummary
    citations: CitationMetricsSummary
    abstention: AbstentionConfusionMatrix
    expected_fact_recall: float | None = None
    expected_fact_recall_note: str = (
        "Deterministic lexical substring coverage over expected_facts on answerable cases; "
        "this is NOT a semantic faithfulness metric."
    )
    faithfulness_score: float | None = None
    faithfulness_note: str = (
        "Optional LLM/semantic faithfulness evaluation is disabled by default (None)."
    )
    operational: LatencyAndTokenSummary
    by_category: dict[str, CategoryBreakdown] = Field(default_factory=dict)
