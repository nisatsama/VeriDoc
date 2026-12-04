"""CLI entrypoint for reproducible RAG evaluations (offline mock by default)."""

from __future__ import annotations

import argparse
import asyncio
import json
import sys
from collections.abc import Sequence
from pathlib import Path
from uuid import UUID

from app.core.config import Settings, get_settings
from app.core.constants import LLMProviderName
from app.core.logging import configure_logging
from app.db.session import create_async_engine_from_settings, create_session_factory
from app.evaluation.mock_adapter import eval_prompt_mock_builder
from app.ingestion.embeddings import SentenceTransformerEmbedder
from app.llm.provider import LLMProvider, build_llm_provider
from app.llm.providers.mock import MockLLMProvider
from app.retrieval.reranker import CrossEncoderReranker
from app.services.evaluation_service import EvaluationService


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    """Parse CLI arguments for the VeriDoc evaluation runner."""
    parser = argparse.ArgumentParser(
        prog="python -m app.evaluation.cli",
        description="Run reproducible VeriDoc RAG evaluation benchmarks.",
    )
    parser.add_argument(
        "--dataset-version",
        type=str,
        default=None,
        help="Versioned evaluation dataset identifier (defaults to eval_default_dataset_version).",
    )
    parser.add_argument(
        "--top-k",
        type=int,
        default=None,
        help="Retrieval cutoff K for Recall@K, Precision@K, MRR@K, and nDCG@K.",
    )
    parser.add_argument(
        "--use-reranker",
        action="store_true",
        help="Enable CrossEncoder reranking on fused retrieval results.",
    )
    parser.add_argument(
        "--provider",
        choices=[LLMProviderName.MOCK.value, LLMProviderName.GEMINI.value],
        default=LLMProviderName.MOCK.value,
        help="LLM backend (defaults to deterministic offline 'mock').",
    )
    parser.add_argument(
        "--confirm-live-llm",
        action="store_true",
        help="Explicit safeguard required when using --provider gemini.",
    )
    parser.add_argument(
        "--compare-run-id",
        type=str,
        default=None,
        help="Optional historical evaluation run UUID to compare against.",
    )
    parser.add_argument(
        "--output-json",
        type=Path,
        default=None,
        help="Optional filesystem path to write the full JSON evaluation report.",
    )
    parser.add_argument(
        "--enforce-gates",
        action="store_true",
        help="Exit with code 1 if any quality gate or baseline comparison regression fails.",
    )
    return parser.parse_args(argv)


def validate_live_llm_guard(args: argparse.Namespace) -> None:
    """Abort before DB/network activity if live Gemini was chosen without explicit confirmation."""
    if args.provider == LLMProviderName.GEMINI.value and not args.confirm_live_llm:
        raise SystemExit(
            "Refusing to run live Gemini evaluation without --confirm-live-llm. "
            "Pass --confirm-live-llm to authorize live API requests and billing, or omit "
            "--provider to use deterministic offline 'mock' mode."
        )


def _build_eval_llm_provider(args: argparse.Namespace, settings: Settings) -> LLMProvider:
    if args.provider == LLMProviderName.MOCK.value:
        return MockLLMProvider(
            model_name="mock-eval-v1",
            response_builder=eval_prompt_mock_builder,
        )
    live_settings = settings.model_copy(update={"llm_provider": LLMProviderName.GEMINI})
    return build_llm_provider(live_settings)


async def run_cli_async(args: argparse.Namespace) -> int:
    """Execute evaluation asynchronously and print structured report JSON."""
    validate_live_llm_guard(args)
    settings = get_settings()
    configure_logging(log_level=settings.log_level, log_format=settings.log_format)

    compare_uuid: UUID | None = None
    if args.compare_run_id:
        compare_uuid = UUID(args.compare_run_id)

    llm_provider = _build_eval_llm_provider(args, settings)
    embedder = SentenceTransformerEmbedder.from_settings(settings)
    reranker = (
        CrossEncoderReranker(model_name=settings.reranker_model_name) if args.use_reranker else None
    )

    engine = create_async_engine_from_settings(settings)
    session_factory = create_session_factory(engine)
    try:
        service = EvaluationService(
            session_factory=session_factory,
            embedder=embedder,
            llm_provider=llm_provider,
            settings=settings,
            reranker=reranker,
        )
        result = await service.run_evaluation(
            dataset_version=args.dataset_version,
            top_k=args.top_k,
            use_reranker=args.use_reranker,
            compare_run_id=compare_uuid,
        )
    finally:
        await engine.dispose()

    report_payload = {
        "run_id": str(result.run_id),
        "dataset_version": result.dataset_version,
        "status": result.status.value,
        "provider": llm_provider.provider_name,
        "model": llm_provider.model_name,
        "reconciled_stale_run_ids": [str(rid) for rid in result.reconciled_stale_run_ids],
        "cleaned_artifacts": {
            "query_logs": result.cleaned_query_logs,
            "documents": result.cleaned_documents,
        },
        "metrics": result.metrics.model_dump(mode="json"),
        "quality_gates": result.gate_report.model_dump(mode="json"),
        "comparison": (
            result.comparison.model_dump(mode="json") if result.comparison is not None else None
        ),
    }

    formatted = json.dumps(report_payload, indent=2)
    if args.output_json is not None:
        args.output_json.parent.mkdir(parents=True, exist_ok=True)
        args.output_json.write_text(formatted + "\n", encoding="utf-8")

    print(formatted)

    if args.enforce_gates:
        if not result.gate_report.passed:
            return 1
        if result.comparison is not None and result.comparison.has_regressions:
            return 1
    return 0


def main(argv: Sequence[str] | None = None) -> int:
    """CLI entrypoint."""
    args = parse_args(argv)
    try:
        return asyncio.run(run_cli_async(args))
    except SystemExit as exc:
        if isinstance(exc.code, int):
            return exc.code
        print(str(exc), file=sys.stderr)
        return 1
    except Exception as exc:
        print(f"Evaluation failed: {type(exc).__name__}: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
