"""Quality gate verification and baseline run regression comparison."""

from __future__ import annotations

from pydantic import BaseModel, Field

from app.evaluation.metrics import EvaluationMetricsSummary, RetrievalModeSummary


class QualityGateThresholds(BaseModel):
    """Configurable pass/fail quality gate bounds for RAG evaluation runs."""

    min_hybrid_recall_at_k: float = Field(default=0.85, ge=0.0, le=1.0)
    min_citation_validity_rate: float = Field(default=0.95, ge=0.0, le=1.0)
    max_invalid_citation_rate: float = Field(default=0.05, ge=0.0, le=1.0)
    min_abstention_precision: float = Field(default=0.85, ge=0.0, le=1.0)
    min_abstention_recall: float = Field(default=0.85, ge=0.0, le=1.0)
    max_false_answer_rate: float = Field(default=0.15, ge=0.0, le=1.0)
    max_false_abstention_rate: float = Field(default=0.15, ge=0.0, le=1.0)


class RetrievalQualityGateThresholds(BaseModel):
    """Configurable retrieval-only quality gates calibrated to documented baselines."""

    min_recall_at_k: float = Field(default=0.75, ge=0.0, le=1.0)
    min_mrr_at_k: float = Field(default=0.60, ge=0.0, le=1.0)
    min_ndcg_at_k: float = Field(default=0.65, ge=0.0, le=1.0)
    min_hit_rate_at_k: float = Field(default=0.80, ge=0.0, le=1.0)
    max_p95_latency_ms: float | None = Field(default=None, ge=0.0)


def evaluate_retrieval_gates(
    summary: RetrievalModeSummary,
    thresholds: RetrievalQualityGateThresholds | None = None,
) -> QualityGateReport:
    """Evaluate retrieval-only quality gates independently of LLM generation."""
    bounds = thresholds or RetrievalQualityGateThresholds()
    checks = [
        _check_min(
            gate_name="retrieval_recall_at_k",
            actual=summary.recall_at_k,
            minimum=bounds.min_recall_at_k,
        ),
        _check_min(
            gate_name="retrieval_mrr_at_k",
            actual=summary.mrr_at_k,
            minimum=bounds.min_mrr_at_k,
        ),
        _check_min(
            gate_name="retrieval_ndcg_at_k",
            actual=summary.ndcg_at_k,
            minimum=bounds.min_ndcg_at_k,
        ),
        _check_min(
            gate_name="retrieval_hit_rate_at_k",
            actual=summary.hit_rate_at_k,
            minimum=bounds.min_hit_rate_at_k,
        ),
    ]
    if bounds.max_p95_latency_ms is not None:
        checks.append(
            _check_max(
                gate_name="retrieval_p95_latency_ms",
                actual=summary.p95_latency_ms,
                maximum=bounds.max_p95_latency_ms,
            )
        )
    return QualityGateReport(passed=all(c.passed for c in checks), checks=checks)


class GateCheckResult(BaseModel):
    """Outcome of a single quality gate assertion."""

    gate_name: str
    passed: bool
    actual_value: float | None
    threshold_rule: str
    reason: str


class QualityGateReport(BaseModel):
    """Overall pass/fail status and detailed gate check diagnostics."""

    passed: bool
    checks: list[GateCheckResult] = Field(default_factory=list)


def _check_min(
    *,
    gate_name: str,
    actual: float | None,
    minimum: float,
) -> GateCheckResult:
    rule = f">= {minimum:.4f}"
    if actual is None:
        return GateCheckResult(
            gate_name=gate_name,
            passed=False,
            actual_value=None,
            threshold_rule=rule,
            reason=f"Metric '{gate_name}' was None (zero eligible denominator).",
        )
    passed = actual >= minimum
    return GateCheckResult(
        gate_name=gate_name,
        passed=passed,
        actual_value=actual,
        threshold_rule=rule,
        reason="Passed." if passed else f"{actual:.4f} is below required minimum {minimum:.4f}.",
    )


def _check_max(
    *,
    gate_name: str,
    actual: float | None,
    maximum: float,
    allow_none_as_zero: bool = False,
) -> GateCheckResult:
    rule = f"<= {maximum:.4f}"
    if actual is None:
        if allow_none_as_zero:
            return GateCheckResult(
                gate_name=gate_name,
                passed=True,
                actual_value=None,
                threshold_rule=rule,
                reason="No citations emitted; invalid rate vacuously within limit.",
            )
        return GateCheckResult(
            gate_name=gate_name,
            passed=False,
            actual_value=None,
            threshold_rule=rule,
            reason=f"Metric '{gate_name}' was None (zero eligible denominator).",
        )
    passed = actual <= maximum
    return GateCheckResult(
        gate_name=gate_name,
        passed=passed,
        actual_value=actual,
        threshold_rule=rule,
        reason="Passed." if passed else f"{actual:.4f} exceeds maximum {maximum:.4f}.",
    )


def evaluate_quality_gates(
    metrics: EvaluationMetricsSummary,
    thresholds: QualityGateThresholds | None = None,
) -> QualityGateReport:
    """Evaluate all configured quality gates against an evaluation run summary."""
    bounds = thresholds or QualityGateThresholds()
    checks = [
        _check_min(
            gate_name="hybrid_recall_at_k",
            actual=metrics.hybrid_retrieval.recall_at_k,
            minimum=bounds.min_hybrid_recall_at_k,
        ),
        _check_min(
            gate_name="citation_validity_rate",
            actual=metrics.citations.citation_validity_rate,
            minimum=bounds.min_citation_validity_rate,
        ),
        _check_max(
            gate_name="invalid_citation_rate",
            actual=metrics.citations.invalid_citation_rate,
            maximum=bounds.max_invalid_citation_rate,
            allow_none_as_zero=True,
        ),
        _check_min(
            gate_name="abstention_precision",
            actual=metrics.abstention.precision,
            minimum=bounds.min_abstention_precision,
        ),
        _check_min(
            gate_name="abstention_recall",
            actual=metrics.abstention.recall,
            minimum=bounds.min_abstention_recall,
        ),
        _check_max(
            gate_name="false_answer_rate",
            actual=metrics.abstention.false_answer_rate,
            maximum=bounds.max_false_answer_rate,
        ),
        _check_max(
            gate_name="false_abstention_rate",
            actual=metrics.abstention.false_abstention_rate,
            maximum=bounds.max_false_abstention_rate,
        ),
    ]
    no_failed_cases = metrics.failed_cases == 0
    checks.append(
        GateCheckResult(
            gate_name="zero_failed_cases",
            passed=no_failed_cases,
            actual_value=float(metrics.failed_cases),
            threshold_rule="== 0",
            reason="Passed." if no_failed_cases else f"{metrics.failed_cases} case(s) failed.",
        )
    )
    return QualityGateReport(
        passed=all(check.passed for check in checks),
        checks=checks,
    )


class MetricDelta(BaseModel):
    """Comparison entry between current evaluation metric and baseline evaluation run."""

    metric_name: str
    baseline_value: float | None
    current_value: float | None
    delta: float | None
    regressed: bool


class RunComparisonReport(BaseModel):
    """Structured metric-by-metric delta report against a baseline run."""

    baseline_run_id: str
    regression_tolerance: float = Field(ge=0.0)
    has_regressions: bool
    deltas: list[MetricDelta] = Field(default_factory=list)


def compare_evaluation_runs(
    *,
    baseline_run_id: str,
    baseline: EvaluationMetricsSummary,
    current: EvaluationMetricsSummary,
    regression_tolerance: float = 0.02,
) -> RunComparisonReport:
    """Compare current metrics against a historical run and flag regressions beyond tolerance."""
    higher_is_better: list[tuple[str, float | None, float | None]] = [
        (
            "hybrid.recall_at_k",
            baseline.hybrid_retrieval.recall_at_k,
            current.hybrid_retrieval.recall_at_k,
        ),
        (
            "hybrid.precision_at_k",
            baseline.hybrid_retrieval.precision_at_k,
            current.hybrid_retrieval.precision_at_k,
        ),
        (
            "hybrid.mrr_at_k",
            baseline.hybrid_retrieval.mrr_at_k,
            current.hybrid_retrieval.mrr_at_k,
        ),
        (
            "hybrid.ndcg_at_k",
            baseline.hybrid_retrieval.ndcg_at_k,
            current.hybrid_retrieval.ndcg_at_k,
        ),
        (
            "lexical.recall_at_k",
            baseline.lexical_retrieval.recall_at_k,
            current.lexical_retrieval.recall_at_k,
        ),
        (
            "semantic.recall_at_k",
            baseline.semantic_retrieval.recall_at_k,
            current.semantic_retrieval.recall_at_k,
        ),
        (
            "citations.citation_validity_rate",
            baseline.citations.citation_validity_rate,
            current.citations.citation_validity_rate,
        ),
        (
            "citations.citation_coverage",
            baseline.citations.citation_coverage,
            current.citations.citation_coverage,
        ),
        (
            "abstention.precision",
            baseline.abstention.precision,
            current.abstention.precision,
        ),
        (
            "abstention.recall",
            baseline.abstention.recall,
            current.abstention.recall,
        ),
        (
            "abstention.f1",
            baseline.abstention.f1,
            current.abstention.f1,
        ),
        (
            "expected_fact_recall",
            baseline.expected_fact_recall,
            current.expected_fact_recall,
        ),
    ]
    lower_is_better: list[tuple[str, float | None, float | None]] = [
        (
            "citations.invalid_citation_rate",
            baseline.citations.invalid_citation_rate,
            current.citations.invalid_citation_rate,
        ),
        (
            "abstention.false_abstention_rate",
            baseline.abstention.false_abstention_rate,
            current.abstention.false_abstention_rate,
        ),
        (
            "abstention.false_answer_rate",
            baseline.abstention.false_answer_rate,
            current.abstention.false_answer_rate,
        ),
    ]

    deltas: list[MetricDelta] = []
    for name, base_val, curr_val in higher_is_better:
        delta = (
            round(curr_val - base_val, 6) if base_val is not None and curr_val is not None else None
        )
        regressed = delta is not None and delta < -regression_tolerance
        deltas.append(
            MetricDelta(
                metric_name=name,
                baseline_value=base_val,
                current_value=curr_val,
                delta=delta,
                regressed=regressed,
            )
        )

    for name, base_val, curr_val in lower_is_better:
        delta = (
            round(curr_val - base_val, 6) if base_val is not None and curr_val is not None else None
        )
        regressed = delta is not None and delta > regression_tolerance
        deltas.append(
            MetricDelta(
                metric_name=name,
                baseline_value=base_val,
                current_value=curr_val,
                delta=delta,
                regressed=regressed,
            )
        )

    return RunComparisonReport(
        baseline_run_id=baseline_run_id,
        regression_tolerance=regression_tolerance,
        has_regressions=any(d.regressed for d in deltas),
        deltas=deltas,
    )
