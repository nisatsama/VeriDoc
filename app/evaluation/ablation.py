"""Reproducible retrieval ablation benchmark comparing lexical, vector, RRF, and reranking."""

from __future__ import annotations

import argparse
import json
import math
import re
import sys
import time
from collections import Counter
from collections.abc import Sequence
from pathlib import Path
from typing import Any
from uuid import UUID, uuid5

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

from app.evaluation.dataset import LoadedEvalDataset, load_eval_dataset
from app.evaluation.gates import (
    QualityGateReport,
    RetrievalQualityGateThresholds,
    evaluate_retrieval_gates,
)
from app.evaluation.metrics import (
    CaseRetrievalMetrics,
    RetrievalCandidate,
    RetrievalModeSummary,
    aggregate_retrieval_mode,
    compute_case_retrieval_metrics,
)
from app.retrieval.fusion import reciprocal_rank_fusion
from app.retrieval.keyword_search import extract_exact_identifiers
from app.retrieval.models import LexicalSearchHit, RetrievalMode, RetrievedChunk, VectorSearchHit
from app.retrieval.reranker import RerankerProtocol

_NAMESPACE = UUID("6b8b4567-327b-4234-a123-123456789abc")
_TOKEN_RE = re.compile(r"[a-z0-9]+(?:[._-][a-z0-9]+)*")


def _build_corpus_chunks(
    dataset: LoadedEvalDataset,
) -> list[tuple[UUID, UUID, str, str, int, int, str, str]]:
    """Build deterministic chunk tuples directly from a verified dataset catalog."""
    rows: list[tuple[UUID, UUID, str, str, int, int, str, str]] = []
    for doc in dataset.documents:
        doc_uuid = uuid5(_NAMESPACE, f"doc:{dataset.version}:{doc.doc_key}")
        chunk_idx = 0
        for page in doc.pages:
            for paragraph in page.paragraphs:
                chunk_uuid = uuid5(
                    _NAMESPACE,
                    f"chunk:{dataset.version}:{doc.doc_key}:{page.page_number}:{chunk_idx}",
                )
                rows.append(
                    (
                        chunk_uuid,
                        doc_uuid,
                        doc.doc_key,
                        doc.filename,
                        page.page_number,
                        chunk_idx,
                        paragraph,
                        page.heading,
                    )
                )
                chunk_idx += 1
    return rows


def _bm25_scores(
    query: str,
    docs_tokens: list[list[str]],
    headings_tokens: list[list[str]],
    *,
    k1: float = 1.5,
    b: float = 0.75,
) -> list[float]:
    """Compute offline BM25 + heading boost + exact-identifier bonus over tokenized passages."""
    q_tokens = _TOKEN_RE.findall(query.lower())
    if not q_tokens or not docs_tokens:
        return [0.0] * len(docs_tokens)

    n_docs = len(docs_tokens)
    avg_len = sum(len(t) for t in docs_tokens) / max(1, n_docs)
    df: Counter[str] = Counter()
    for tokens in docs_tokens:
        for tok in set(tokens):
            df[tok] += 1

    identifiers = [ident.lower() for ident in extract_exact_identifiers(query)]
    scores: list[float] = []
    for tokens, h_tokens in zip(docs_tokens, headings_tokens, strict=True):
        tf = Counter(tokens)
        dl = len(tokens)
        score = 0.0
        for qt in q_tokens:
            freq = tf.get(qt, 0)
            if freq == 0:
                continue
            idf = math.log(1.0 + (n_docs - df[qt] + 0.5) / (df[qt] + 0.5))
            denom = freq + k1 * (1.0 - b + b * (dl / max(1.0, avg_len)))
            score += idf * ((freq * (k1 + 1.0)) / denom)

        heading_set = set(h_tokens)
        if any(qt in heading_set for qt in q_tokens):
            score += 0.35

        if identifiers:
            joined = " ".join(tokens)
            for ident in identifiers:
                if ident in joined:
                    score += 2.0

        scores.append(score)
    return scores


def run_offline_ablation(
    dataset_version: str = "v2",
    *,
    ks: Sequence[int] = (5, 10),
    candidate_k: int = 20,
    rrf_k: int = 60,
    reranker: RerankerProtocol | None = None,
    gate_thresholds: RetrievalQualityGateThresholds | None = None,
    base_dir: Path | None = None,
) -> dict[str, Any]:
    """Run deterministic offline retrieval ablation (zero DB or network dependencies).

    NOTE: Offline mode uses BM25-like lexical scoring and TF-IDF cosine similarity as
    reproducible proxies for PostgreSQL FTS and pgvector BGE embeddings respectively.
    """
    dataset = load_eval_dataset(dataset_version, base_dir=base_dir)
    corpus = _build_corpus_chunks(dataset)
    doc_key_by_filename = {doc.filename: doc.doc_key for doc in dataset.documents}

    contents = [row[6] for row in corpus]
    headings = [row[7] for row in corpus]
    docs_tokens = [_TOKEN_RE.findall(c.lower()) for c in contents]
    headings_tokens = [_TOKEN_RE.findall(h.lower()) for h in headings]

    tfidf = TfidfVectorizer(ngram_range=(1, 2), sublinear_tf=True, stop_words="english")
    doc_matrix = tfidf.fit_transform(contents)

    modes: list[RetrievalMode] = [
        RetrievalMode.LEXICAL,
        RetrievalMode.VECTOR,
        RetrievalMode.HYBRID,
    ]
    if reranker is not None:
        modes.append(RetrievalMode.HYBRID_RERANK)

    results_by_mode: dict[str, dict[str, Any]] = {}
    for mode in modes:
        per_k_cases: dict[int, list[CaseRetrievalMetrics]] = {k: [] for k in ks}
        latencies_ms: list[float] = []
        rerank_latencies_ms: list[float] = []
        candidate_counts: list[int] = []
        max_k = max(ks)

        for case in dataset.cases:
            started = time.perf_counter()
            lexical_hits: list[LexicalSearchHit] = []
            vector_hits: list[VectorSearchHit] = []

            if mode in (RetrievalMode.LEXICAL, RetrievalMode.HYBRID, RetrievalMode.HYBRID_RERANK):
                lex_scores = _bm25_scores(case.question, docs_tokens, headings_tokens)
                ranked_lex = sorted(
                    ((idx, s) for idx, s in enumerate(lex_scores) if s > 0.0),
                    key=lambda item: (-item[1], item[0]),
                )[: max(candidate_k, max_k)]
                for rank_idx, (idx, score) in enumerate(ranked_lex, start=1):
                    row = corpus[idx]
                    lexical_hits.append(
                        LexicalSearchHit(
                            chunk_id=row[0],
                            document_id=row[1],
                            filename=row[3],
                            content=row[6],
                            page_number=row[4],
                            chunk_index=row[5],
                            token_count=len(docs_tokens[idx]),
                            score=score,
                            rank=rank_idx,
                            section_title=row[7],
                        )
                    )

            if mode in (RetrievalMode.VECTOR, RetrievalMode.HYBRID, RetrievalMode.HYBRID_RERANK):
                q_vec = tfidf.transform([case.question])
                sims = np.asarray(cosine_similarity(q_vec, doc_matrix)).ravel()
                ranked_vec = np.argsort(-sims)[: max(candidate_k, max_k)]
                for rank_idx, raw_idx in enumerate(ranked_vec, start=1):
                    idx = int(raw_idx)
                    sim = float(sims[idx])
                    if sim <= 0.0:
                        continue
                    row = corpus[idx]
                    vector_hits.append(
                        VectorSearchHit(
                            chunk_id=row[0],
                            document_id=row[1],
                            filename=row[3],
                            content=row[6],
                            page_number=row[4],
                            chunk_index=row[5],
                            token_count=len(docs_tokens[idx]),
                            similarity=sim,
                            distance=1.0 - sim,
                            rank=rank_idx,
                            section_title=row[7],
                        )
                    )

            fused: list[RetrievedChunk] = reciprocal_rank_fusion(
                lexical_hits,
                vector_hits,
                rrf_k=rrf_k,
                top_k=max(candidate_k, max_k),
            )
            candidate_counts.append(len(fused))

            rerank_ms = 0.0
            final_chunks = fused
            if mode == RetrievalMode.HYBRID_RERANK and reranker is not None and fused:
                t_r = time.perf_counter()
                final_chunks = reranker.rerank(case.question, fused, top_k=max_k)
                rerank_ms = (time.perf_counter() - t_r) * 1000.0
                rerank_latencies_ms.append(rerank_ms)

            elapsed_ms = (time.perf_counter() - started) * 1000.0
            latencies_ms.append(elapsed_ms)

            candidates = [
                RetrievalCandidate(
                    chunk_id=str(ch.chunk_id),
                    doc_key=doc_key_by_filename.get(ch.filename, ch.filename),
                    page_number=ch.page_number,
                    content=ch.content,
                    score=ch.rerank_score if ch.rerank_score is not None else ch.rrf_score,
                    rank=rank_idx,
                )
                for rank_idx, ch in enumerate(final_chunks, start=1)
            ]
            for k in ks:
                per_k_cases[k].append(
                    compute_case_retrieval_metrics(
                        candidates=candidates,
                        relevant_anchors=case.relevant_anchors,
                        k=k,
                    )
                )

        summaries: dict[str, dict[str, Any]] = {}
        for k in ks:
            summary: RetrievalModeSummary = aggregate_retrieval_mode(
                per_k_cases[k],
                k=k,
                latencies_ms=latencies_ms,
                rerank_latencies_ms=rerank_latencies_ms or None,
                candidate_counts=candidate_counts,
            )
            summaries[f"@{k}"] = summary.model_dump(mode="json")

        results_by_mode[mode.value] = summaries

    primary_k = 5 if 5 in ks else ks[0]
    hybrid_summary = RetrievalModeSummary.model_validate(
        results_by_mode[RetrievalMode.HYBRID.value][f"@{primary_k}"]
    )
    gate_report: QualityGateReport = evaluate_retrieval_gates(hybrid_summary, gate_thresholds)

    return {
        "backend": "offline-tfidf-bm25-proxy",
        "dataset_version": dataset.version,
        "dataset_description": dataset.manifest.model_dump(mode="json"),
        "synthetic_notice": (
            "Dataset is synthetic and offline backend uses BM25/TF-IDF proxies rather than "
            "live PostgreSQL pgvector + BAAI/bge-small-en-v1.5."
        ),
        "config": {
            "ks": list(ks),
            "candidate_k": candidate_k,
            "rrf_k": rrf_k,
            "reranker_enabled": reranker is not None,
        },
        "modes": results_by_mode,
        "quality_gates": gate_report.model_dump(mode="json"),
    }


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    """Parse CLI flags for the retrieval ablation runner."""
    parser = argparse.ArgumentParser(
        prog="python -m app.evaluation.ablation",
        description="Run reproducible retrieval ablation benchmarks.",
    )
    parser.add_argument("--dataset-version", default="v2", help="Dataset version (v1, v2).")
    parser.add_argument("--ks", default="5,10", help="Comma-separated K cutoffs (e.g. 5,10).")
    parser.add_argument("--candidate-k", type=int, default=20, help="Candidate pool size.")
    parser.add_argument("--rrf-k", type=int, default=60, help="RRF smoothing constant k.")
    parser.add_argument(
        "--output-json",
        type=Path,
        default=None,
        help="Optional path to save full JSON ablation output.",
    )
    parser.add_argument(
        "--enforce-gates",
        action="store_true",
        help="Exit with code 1 if hybrid retrieval quality gates fail.",
    )
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    """Execute offline ablation CLI and return 0 (pass), 1 (gate fail), or 2 (infra error)."""
    args = parse_args(argv)
    try:
        ks = tuple(int(part.strip()) for part in args.ks.split(",") if part.strip())
        if not ks or any(k < 1 for k in ks):
            raise ValueError("--ks must contain positive integers.")
        report = run_offline_ablation(
            dataset_version=args.dataset_version,
            ks=ks,
            candidate_k=args.candidate_k,
            rrf_k=args.rrf_k,
        )
    except Exception as exc:
        print(f"Ablation infrastructure/config error: {type(exc).__name__}: {exc}", file=sys.stderr)
        return 2

    formatted = json.dumps(report, indent=2)
    if args.output_json is not None:
        args.output_json.parent.mkdir(parents=True, exist_ok=True)
        args.output_json.write_text(formatted + "\n", encoding="utf-8")
    print(formatted)

    if args.enforce_gates and not report["quality_gates"]["passed"]:
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
