# Retrieval Architecture & Evaluation — VeriDoc

## 1. Retrieval Pipeline Overview

VeriDoc uses a modular hybrid retrieval pipeline (`app/services/retrieval_service.py`) over PostgreSQL 16 + `pgvector`:

1. **Lexical channel (`app/retrieval/keyword_search.py`)**:
   - PostgreSQL `TSVECTOR` (`english`, GIN index `ix_document_chunks_search_vector`) with `websearch_to_tsquery` OR + strict phrase ranking (`ts_rank_cd`).
   - Exact-identifier extraction (`HR-2026-101`, `SEC-2026-409`, `LEG-4.3`, API paths, filenames, `SCREAMING_SNAKE_CASE`) with escaped `LIKE`/`ILIKE` boosts.
   - Accelerated in migration `0006_pg_trgm_chunk_content` with `pg_trgm` GIN index (`ix_document_chunks_content_trgm`) on `document_chunks.content`.
   - Phase 2 section/title lexical boosts (`+0.35` matching `document_chunks.section_title`, `+0.15` matching `documents.title`).
2. **Semantic channel (`app/retrieval/vector_search.py`, `app/repositories/chunk_repository.py`)**:
   - `BAAI/bge-small-en-v1.5` (384-dim L2-normalized vectors, query prefix applied consistently across API and worker).
   - `pgvector` cosine distance `<=>` with HNSW index (`m=16, ef_construction=64`, `vector_cosine_ops`).
3. **Rank fusion (`app/retrieval/fusion.py`)**:
   - Deterministic Reciprocal Rank Fusion (`rrf_k=60`), deduplicated by `chunk_id`, preserving `section_title`/`section_level` and deterministic tie-breaking.
4. **Optional CrossEncoder reranking (`app/retrieval/reranker.py`)**:
   - `cross-encoder/ms-marco-MiniLM-L-6-v2`, disabled by default (`RERANKER_ENABLED=false`).
   - Requesting `use_reranker=True` or `mode=RetrievalMode.HYBRID_RERANK` while disabled raises `400 RERANKER_DISABLED`.
   - Model load, inference, or score-count mismatches raise explicit `503 RERANKER_ERROR` instead of silently falling back.

## 2. Selectable Modes, Metadata Filters & Telemetry

- `RetrievalMode`: `lexical`, `vector`, `hybrid` (default), `hybrid_rerank`.
- `RetrievalFilters`: normalized `categories`, `source_formats`, `languages`, and `section_query`, enforced identically on both SQL lexical and `pgvector` queries.
- `RetrievalTimings`: `lexical_ms`, `vector_ms`, `fusion_ms`, `rerank_ms`, `total_ms` plus `candidate_count` on every `RetrievalResult`.

## 3. Evaluation Datasets & Quality Gates

- **`evals/datasets/v1/`** *(synthetic)*: 4 policy/engineering PDF specs, 36 cases (`24` answerable, `2` difficult retrieval, `10` unanswerable).
- **`evals/datasets/v2/`** *(synthetic, multi-domain)*: 6 domain specs (`hr_policy`, `technical`, `legal`, `financial`, `research`, `business_report`), 24 cases (`17` answerable, `2` difficult retrieval, `5` unanswerable) covering exact identifiers, short/long paraphrases, multi-section synthesis, heading/metadata queries, hard negatives, ambiguous single-word queries, and absent-information queries.
- **Metrics (`app/evaluation/metrics.py`)**: `Recall@K`, fixed-slot `Precision@K`, `MRR@K`, deduplicated graded `nDCG@K`, `HitRate@K`, `mean_latency_ms`, `p95_latency_ms`, `mean_rerank_latency_ms`, and `mean_candidate_count`.
- **Quality gates (`app/evaluation/gates.py`)**: `evaluate_retrieval_gates()` checks `retrieval_recall_at_k`, `retrieval_mrr_at_k`, `retrieval_ndcg_at_k`, `retrieval_hit_rate_at_k`, and optional `max_p95_latency_ms`. CLI exit codes distinguish `0` (pass), `1` (gate failure), and `2` (infrastructure/config error).

## 4. Measured Offline Ablation Results

> **Notice**: Docker/PostgreSQL and Hugging Face downloads were unavailable locally during Phase 3 verification. The numbers below were measured via `python -m app.evaluation.ablation` using the **offline BM25/TF-IDF proxy backend** on **synthetic** corpora (`candidate_k=20`, `rrf_k=60`, `reranker_enabled=false`). They verify pipeline mechanics and regression stability — **not** live `pgvector` + `BAAI/bge-small-en-v1.5` + `CrossEncoderReranker` quality on real-world documents.

### Dataset `v2` (Synthetic, 6 docs, 19 eligible retrieval cases)

| Mode | Recall@5 | Recall@10 | MRR@5 | nDCG@5 | nDCG@10 | Precision@5 | HitRate@5 | Mean Latency | p95 Latency | Mean Candidates |
|---|---|---|---|---|---|---|---|---|---|---|
| `lexical` (BM25 + heading/ID) | `0.921053` | `0.921053` | `0.947368` | `0.933998` | `0.933998` | `0.221053` | `0.947368` | `0.518 ms` | `0.688 ms` | `11.08` |
| `vector` (TF-IDF proxy) | `0.921053` | `0.921053` | `0.921053` | `0.918798` | `0.918798` | `0.221053` | `0.947368` | `1.309 ms` | `1.839 ms` | `3.08` |
| `hybrid` (RRF `k=60`) | `0.921053` | `0.921053` | `0.921053` | `0.918798` | `0.918798` | `0.221053` | `0.947368` | `1.771 ms` | `1.994 ms` | `11.29` |

*Observation*: On the offline TF-IDF proxy, `lexical` slightly outperformed `vector` and `hybrid` on `MRR@5` (`0.947` vs `0.921`) and `nDCG@5` (`0.934` vs `0.919`). Real semantic paraphrase gains require benchmarking against dense `BAAI/bge-small-en-v1.5` embeddings in PostgreSQL/`pgvector`.

### Dataset `v1` (Synthetic, 4 docs, 26 eligible retrieval cases)

| Mode | Recall@5 | Recall@10 | MRR@5 | nDCG@5 | nDCG@10 | Precision@5 | HitRate@5 | Mean Latency | p95 Latency | Mean Candidates |
|---|---|---|---|---|---|---|---|---|---|---|
| `lexical` (BM25 + heading/ID) | `0.884615` | `0.884615` | `0.884615` | `0.882030` | `0.882030` | `0.192308` | `0.884615` | `0.795 ms` | `1.153 ms` | `16.72` |
| `vector` (TF-IDF proxy) | `0.884615` | `0.884615` | `0.884615` | `0.882030` | `0.882030` | `0.192308` | `0.884615` | `1.536 ms` | `2.296 ms` | `9.78` |
| `hybrid` (RRF `k=60`) | `0.884615` | `0.884615` | `0.884615` | `0.882030` | `0.882030` | `0.192308` | `0.884615` | `3.333 ms` | `5.355 ms` | `16.81` |

## 5. Reproduction Commands

```powershell
# Offline ablation benchmark (zero DB or Hugging Face downloads)
.\.venv\Scripts\python.exe -m app.evaluation.ablation --dataset-version v1 --ks 5,10 --enforce-gates
.\.venv\Scripts\python.exe -m app.evaluation.ablation --dataset-version v2 --ks 5,10 --enforce-gates

# Full PostgreSQL + pgvector + real BGE evaluation (requires running Docker stack)
docker compose exec -T api python -m app.evaluation.cli --dataset-version v1 --top-k 5 --enforce-gates
docker compose exec -T api python -m app.evaluation.cli --dataset-version v2 --top-k 5 --enforce-gates
docker compose exec -T api python -m app.evaluation.cli --dataset-version v2 --top-k 5 --use-reranker
```
