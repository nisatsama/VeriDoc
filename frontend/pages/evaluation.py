"""Read-only Evaluation Dashboard rendering persisted M9 run summaries."""

from __future__ import annotations

from typing import Any

import streamlit as st

from frontend.api_client import VeriDocAPIClient
from frontend.exceptions import BackendAPIError, BackendConnectionError
from frontend.formatting import (
    format_optional_float,
    format_timestamp,
    get_status_label_and_tone,
)
from frontend.models import EvaluationRunSummaryModel
from frontend.pages import render_backend_error


def _format_run_option(run: EvaluationRunSummaryModel) -> str:
    label, _ = get_status_label_and_tone(run.status)
    return (
        f"{run.dataset_version} | {label} | {format_timestamp(run.created_at)} "
        f"({str(run.run_id)[:8]})"
    )


def _extract_retrieval_rows(metrics: dict[str, Any]) -> list[dict[str, Any]]:
    channels = (
        ("Hybrid (FTS + Vector + RRF)", metrics.get("hybrid_retrieval")),
        ("Semantic (pgvector)", metrics.get("semantic_retrieval")),
        ("Lexical (FTS + Exact Boost)", metrics.get("lexical_retrieval")),
    )
    rows: list[dict[str, Any]] = []
    for channel_name, data in channels:
        if not isinstance(data, dict):
            continue
        rows.append(
            {
                "Channel": channel_name,
                "Top-K": data.get("top_k", "—"),
                "Eligible Cases": data.get("eligible_cases", "—"),
                "Recall@K": format_optional_float(data.get("recall_at_k")),
                "Precision@K": format_optional_float(data.get("precision_at_k")),
                "MRR@K": format_optional_float(data.get("mrr_at_k")),
                "NDCG@K": format_optional_float(data.get("ndcg_at_k")),
            }
        )
    return rows


def render_evaluation_run_details(run: EvaluationRunSummaryModel) -> None:
    """Render safe aggregate metrics for a single persisted evaluation run."""
    metrics = run.metrics if isinstance(run.metrics, dict) else {}
    config = run.config if isinstance(run.config, dict) else {}

    status_label, status_tone = get_status_label_and_tone(run.status)
    if status_tone == "error":
        st.error(f"Run Status: **{status_label}** (`{run.status}`)")
    elif status_tone == "warning":
        st.warning(f"Run Status: **{status_label}** (`{run.status}`)")
    else:
        st.success(f"Run Status: **{status_label}** (`{run.status}`)")

    if run.failure_summary:
        st.error(f"Failure Summary: {run.failure_summary}")

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Dataset Version", run.dataset_version)
    c2.metric("Total Cases", metrics.get("total_cases", "—"))
    c3.metric("Completed Cases", metrics.get("completed_cases", "—"))
    c4.metric("Failed Cases", metrics.get("failed_cases", "—"))

    st.caption(
        f"Run ID: `{run.run_id}` · Created: {format_timestamp(run.created_at)} · "
        f"Completed: {format_timestamp(run.completed_at)} · "
        f"Last Heartbeat: {format_timestamp(run.heartbeat_at)}"
    )

    provider_name = str(config.get("provider") or "unknown")
    model_name = str(config.get("model") or "unknown")
    embedding_model = str(config.get("embedding_model") or "unknown")
    top_k_val = config.get("top_k", metrics.get("top_k", "—"))
    st.info(
        f"Run configuration: `provider={provider_name}`, `model={model_name}`, "
        f"`embedding_model={embedding_model}`, `top_k={top_k_val}`, "
        f"`use_reranker={config.get('use_reranker', False)}`. "
        "Synthetic or mock-provider runs validate pipeline behavior only and do not "
        "guarantee production accuracy."
    )

    st.subheader("Retrieval Metrics")
    retrieval_rows = _extract_retrieval_rows(metrics)
    if retrieval_rows:
        st.dataframe(retrieval_rows, use_container_width=True, hide_index=True)
    else:
        st.info("No retrieval metrics recorded for this run.")

    st.subheader("Citation & Abstention Metrics")
    citations = metrics.get("citations") if isinstance(metrics.get("citations"), dict) else {}
    abstention = metrics.get("abstention") if isinstance(metrics.get("abstention"), dict) else {}

    cit_col, abs_col = st.columns(2)
    with cit_col:
        st.markdown("**Citations & Facts**")
        m1, m2 = st.columns(2)
        m1.metric(
            "Citation Validity Rate",
            format_optional_float(citations.get("citation_validity_rate"), percentage=True),
        )
        m2.metric(
            "Invalid Citation Rate",
            format_optional_float(citations.get("invalid_citation_rate"), percentage=True),
        )
        m3, m4 = st.columns(2)
        m3.metric(
            "Metadata Consistency",
            format_optional_float(citations.get("metadata_consistency_rate"), percentage=True),
        )
        m4.metric(
            "Expected Fact Recall",
            format_optional_float(metrics.get("expected_fact_recall"), percentage=True),
        )
        st.caption(
            f"Verified citations: {citations.get('verified_citations', '—')} / "
            f"{citations.get('total_citations', '—')} · "
            f"Invalid: {citations.get('invalid_citations', '—')}"
        )

    with abs_col:
        st.markdown("**Abstention & Honesty**")
        a1, a2 = st.columns(2)
        a1.metric(
            "Abstention Precision",
            format_optional_float(abstention.get("precision")),
        )
        a2.metric(
            "Abstention Recall",
            format_optional_float(abstention.get("recall")),
        )
        a3, a4 = st.columns(2)
        a3.metric(
            "False-Abstention Rate",
            format_optional_float(abstention.get("false_abstention_rate"), percentage=True),
        )
        a4.metric(
            "False-Answer Rate",
            format_optional_float(abstention.get("false_answer_rate"), percentage=True),
        )
        st.caption(
            f"Confusion matrix — TP: {abstention.get('tp', '—')}, "
            f"TN: {abstention.get('tn', '—')}, "
            f"FP: {abstention.get('fp', '—')}, FN: {abstention.get('fn', '—')}"
        )

    st.subheader("Semantic Faithfulness & Latency")
    f1, f2, f3, f4 = st.columns(4)
    f1.metric("Semantic Faithfulness", format_optional_float(metrics.get("faithfulness_score")))
    operational = metrics.get("operational") if isinstance(metrics.get("operational"), dict) else {}
    f2.metric(
        "Mean Latency (ms)",
        format_optional_float(operational.get("mean_latency_ms"), digits=1),
    )
    f3.metric(
        "P95 Latency (ms)",
        format_optional_float(operational.get("p95_latency_ms"), digits=1),
    )
    f4.metric("Total Tokens", operational.get("total_tokens", "—"))

    faithfulness_note = metrics.get("faithfulness_note")
    if faithfulness_note:
        st.caption(f"Faithfulness status: {faithfulness_note}")

    st.subheader("Quality Gates")
    quality_gates = metrics.get("quality_gates")
    if isinstance(quality_gates, dict):
        gate_passed = bool(quality_gates.get("passed"))
        if gate_passed:
            st.success("All persisted quality gates passed.")
        else:
            st.error("One or more persisted quality gates failed.")
        checks = quality_gates.get("checks")
        if isinstance(checks, list) and checks:
            st.dataframe(checks, use_container_width=True, hide_index=True)
    else:
        st.info(
            "Quality-gate pass/fail reports are not persisted inside this run's summary "
            "payload; gate enforcement is executed during CLI runs (`--enforce-gates`)."
        )


def render_evaluation_page(client: VeriDocAPIClient) -> None:
    """Render the read-only Evaluation Dashboard."""
    st.title("Evaluation Dashboard (Read-Only)")
    st.caption(
        "Inspect persisted Milestone 9 evaluation run summaries returned by "
        "`GET /api/v1/evaluations/results`. Evaluation execution remains CLI-only."
    )

    filter_col, refresh_col = st.columns([3, 1])
    with filter_col:
        dataset_filter = st.text_input(
            "Filter by dataset version (optional, e.g. v1)",
            value="",
            max_chars=32,
            key="eval_dataset_filter",
        ).strip()
    with refresh_col:
        st.write("")
        st.write("")
        if st.button("Refresh Runs", key="eval_refresh_btn", use_container_width=True):
            st.rerun()

    try:
        eval_list = client.list_evaluation_runs(
            dataset_version=dataset_filter or None,
            limit=20,
            offset=0,
        )
    except (BackendConnectionError, BackendAPIError) as exc:
        render_backend_error(exc, context="Failed to load evaluation runs")
        return

    if not eval_list.items:
        st.info(
            "No persisted evaluation runs found. Run the CLI evaluator "
            "(`python -m app.evaluation.cli --dataset-version v1 --enforce-gates`) "
            "to record a benchmark run."
        )
        return

    run_by_id = {str(item.run_id): item for item in eval_list.items}
    selected_run_id = st.selectbox(
        "Select an evaluation run",
        options=list(run_by_id.keys()),
        format_func=lambda rid: _format_run_option(run_by_id[rid]),
        key="eval_run_selector",
    )
    render_evaluation_run_details(run_by_id[selected_run_id])
