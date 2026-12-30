"""Unit tests for eval dataset v2, retrieval ablation runner, and retrieval quality gates."""

from __future__ import annotations

import pytest
from app.evaluation.ablation import main as ablation_main
from app.evaluation.ablation import run_offline_ablation
from app.evaluation.dataset import load_eval_dataset
from app.evaluation.gates import (
    RetrievalQualityGateThresholds,
    evaluate_retrieval_gates,
)
from app.evaluation.metrics import RetrievalModeSummary
from app.retrieval.models import RetrievedChunk


class _FakeReranker:
    def rerank(
        self,
        query: str,
        candidates: list[RetrievedChunk],
        *,
        top_k: int,
    ) -> list[RetrievedChunk]:
        q_terms = set(query.lower().split())
        scored = sorted(
            candidates,
            key=lambda c: -len(q_terms & set(c.content.lower().split())),
        )
        return scored[:top_k]


@pytest.mark.unit
def test_v2_dataset_passes_integrity_and_anchor_checks() -> None:
    dataset = load_eval_dataset("v2")
    assert dataset.version == "v2"
    assert len(dataset.documents) == 6
    assert len(dataset.cases) == 24
    assert dataset.manifest.category_counts == {
        "answerable": 17,
        "difficult_retrieval": 2,
        "unanswerable": 5,
    }


@pytest.mark.unit
def test_offline_ablation_is_reproducible_and_supports_reranker() -> None:
    run_a = run_offline_ablation("v2", ks=(5, 10), candidate_k=20, rrf_k=60)
    run_b = run_offline_ablation("v2", ks=(5, 10), candidate_k=20, rrf_k=60)

    assert set(run_a["modes"]) == {"lexical", "vector", "hybrid"}
    for mode in ("lexical", "vector", "hybrid"):
        for k in ("@5", "@10"):
            m_a = run_a["modes"][mode][k]
            m_b = run_b["modes"][mode][k]
            assert m_a["recall_at_k"] == m_b["recall_at_k"]
            assert m_a["mrr_at_k"] == m_b["mrr_at_k"]
            assert m_a["ndcg_at_k"] == m_b["ndcg_at_k"]
            assert m_a["hit_rate_at_k"] == m_b["hit_rate_at_k"]
            assert m_a["eligible_cases"] == 19

    with_rerank = run_offline_ablation("v2", ks=(5,), reranker=_FakeReranker())
    assert "hybrid_rerank" in with_rerank["modes"]
    assert with_rerank["modes"]["hybrid_rerank"]["@5"]["mean_rerank_latency_ms"] is not None


@pytest.mark.unit
def test_retrieval_quality_gates_and_cli_exit_codes() -> None:
    summary = RetrievalModeSummary(
        top_k=5,
        eligible_cases=10,
        recall_at_k=0.90,
        precision_at_k=0.25,
        mrr_at_k=0.80,
        ndcg_at_k=0.82,
        hit_rate_at_k=0.90,
        p95_latency_ms=12.5,
    )
    ok_report = evaluate_retrieval_gates(
        summary,
        RetrievalQualityGateThresholds(
            min_recall_at_k=0.85,
            min_mrr_at_k=0.75,
            min_ndcg_at_k=0.80,
            min_hit_rate_at_k=0.85,
            max_p95_latency_ms=50.0,
        ),
    )
    assert ok_report.passed is True

    slow_report = evaluate_retrieval_gates(
        summary,
        RetrievalQualityGateThresholds(max_p95_latency_ms=5.0),
    )
    assert slow_report.passed is False

    # Invalid dataset version produces exit code 2 (infrastructure/config error), not 1.
    assert ablation_main(["--dataset-version", "does_not_exist"]) == 2
    assert ablation_main(["--dataset-version", "v2", "--ks", "0"]) == 2
