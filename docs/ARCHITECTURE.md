# System Architecture — VeriDoc

## 1. Architectural Style

VeriDoc uses a **modular monolith** architecture. All domain logic, data models, retrieval algorithms, LLM orchestration, and evaluation routines reside in a single cohesive Python package (`app/`). At runtime, the system runs two stateless compute processes alongside stateful infrastructure:

1. **API Server (`FastAPI`)**: Handles synchronous HTTP requests (uploads, metadata queries, Q&A queries, evaluation triggers, health checks).
2. **Background Worker (`ARQ`)**: Consumes asynchronous document ingestion jobs from Redis so PDF parsing, chunking, and embedding generation never block HTTP request threads.
3. **Frontend (`Streamlit`)**: A thin presentation layer under `frontend/` that communicates exclusively with the FastAPI backend via `/api/v1` REST endpoints.

---

## 2. High-Level Component Diagram

```mermaid
flowchart LR
    UI["Streamlit Frontend"] -->|"HTTP REST (/api/v1)"| API["FastAPI API Layer"]
    API -->|"Service Calls"| SVC["Service Layer"]
    SVC -->|"SQLAlchemy 2.x"| DB[("PostgreSQL + pgvector")]
    API -->|"Save PDF"| FS["Local / Persistent Storage"]
    API -->|"Enqueue Job"| REDIS[("Redis")]
    REDIS -->|"Dequeue Job"| WORKER["ARQ Background Worker"]
    WORKER -->|"Read PDF"| FS
    WORKER -->|"Parse + Chunk + Embed"| ING["Ingestion Pipeline"]
    ING -->|"Persist Chunks & Vectors"| DB
    SVC -->|"Lexical + Vector + RRF"| RET["Hybrid Retrieval Engine"]
    RET -->|"Query FTS & pgvector"| DB
    SVC -->|"Evidence Prompt"| LLM["LLM Provider Interface"]
    SVC -->|"Deterministic Checks"| CIT["Citation & Abstention Engine"]
```

---

## 3. Layer Responsibilities

### Layer A: Presentation Layer (`frontend/`)
- Three screens: **Document Library**, **Ask Documents**, and **Evaluation Dashboard**.
- Strictly consumes FastAPI endpoints; contains zero database access, embedding code, or prompt logic.

### Layer B: API Layer (`app/api/`)
- Versioned under `/api/v1` (plus root `/health` endpoint).
- Request/response validation with Pydantic v2 schemas (`app/schemas/`).
- Dependency injection (`app/api/dependencies.py`) providing DB sessions, Redis pools, and service instances.
- Translates domain exceptions into consistent HTTP status codes and structured JSON error bodies.

### Layer C: Service Layer (`app/services/`)
- `DocumentService`: File validation, SHA-256 checksum deduplication, storage management, metadata queries, safe deletion.
- `IngestionService`: Job creation, status transitions (`QUEUED` → `PROCESSING` → `COMPLETED`/`FAILED`), retry coordination, idempotency guards.
- `RetrievalService`: Orchestrates lexical search, vector search, RRF fusion, and optional reranking across selected completed documents.
- `GenerationService`: Coordinates retrieval, evidence formatting, LLM invocation, citation verification, abstention logic, and query logging.
- `CitationService`: Deterministic verification of every generated citation against retrieved evidence and persisted chunk metadata.
- `EvaluationService`: Executes reproducible benchmark datasets, computes retrieval/citation/abstention/generation/latency metrics, and persists run results.

### Layer D & E: Ingestion Pipeline & Background Processing (`app/ingestion/`, `app/workers/`)
- **Flow**:
  1. `POST /api/v1/documents/upload` validates extension, content-type, size, and PDF magic bytes (`%PDF-`), computes SHA-256, writes to a UUID-named path under storage root, inserts `documents` (`QUEUED`) + `ingestion_jobs` (`QUEUED`) in one transaction, and enqueues an ARQ task in Redis.
  2. ARQ worker picks up `process_document(document_id, job_id)`, atomically marks job/document `PROCESSING`, and increments `attempts`.
  3. **PDF Parser (`pdf_parser.py`)**: Extracts per-page text with PyMuPDF (`fitz`), tracking `page_number` (1-indexed). Rejects encrypted, corrupted, or zero-text PDFs with explicit sanitized failure messages.
  4. **Text Normalizer & Chunker (`chunker.py`)**: Normalizes whitespace/control characters and performs structure-aware splitting (respecting paragraph/heading/sentence boundaries first before falling back to token/character limits) with configurable chunk size and overlap, preserving `page_number` and `chunk_index`.
  5. **Embedder (`embeddings.py`)**: Generates 384-dimensional L2-normalized embeddings via `BAAI/bge-small-en-v1.5`.
  6. **Persistence**: Inside a transaction, deletes any stale partial chunks for `document_id` (making retries idempotent), inserts all `document_chunks`, updates `page_count` and sets status `COMPLETED`. On exception, updates job `FAILED` with sanitized error details and marks document `FAILED` after exhausting retries.

### Layer F: Database Layer (`app/db/`, `app/repositories/`)
- PostgreSQL 16 with `pgvector` extension.
- Stores `documents`, `document_chunks` (with `vector(384)` and `tsvector`), `ingestion_jobs`, `query_logs`, and `evaluation_runs`.
- See [DATABASE_DESIGN.md](DATABASE_DESIGN.md) for schema, constraints, and indexes.

### Layer G: Hybrid Retrieval Layer (`app/retrieval/`)
1. **Lexical Search (`keyword_search.py`)**: Uses PostgreSQL full-text search (`websearch_to_tsquery` / `plainto_tsquery` on `search_vector` with `ts_rank_cd`) to capture exact identifiers (`HR-2026-014`, `EMP-1045`, `4.2.1`), acronyms, and exact numbers.
2. **Semantic Search (`vector_search.py`)**: Embeds the user query with `BAAI/bge-small-en-v1.5` (including BGE query prefix if configured/consistent) and performs cosine distance search (`<=>`) in `pgvector`.
3. **Reciprocal Rank Fusion (`fusion.py`)**: Merges ranked lists using:
   $$\text{RRF}(d) = \sum_{r \in \{\text{lexical}, \text{vector}\}} \frac{1}{k + \text{rank}_r(d)}$$
   with default constant $k = 60$, deduplicating by `chunk_id` and preserving source metadata.
4. **Optional Reranker (`reranker.py`)**: Cross-encoder (`cross-encoder/ms-marco-MiniLM-L-6-v2`) disabled by default until Milestone 6/9 benchmarks validate latency vs. accuracy trade-offs.

### Layer H: LLM Generation (`app/llm/`)
- Abstract `LLMProvider` interface (`provider.py`) decoupling business logic from specific vendor SDKs.
- Primary provider: Gemini API (`google-genai`), selected for structured JSON output support and low latency; `MockLLMProvider` provided strictly for automated unit/integration tests.
- **Prompt Security**: Retrieved chunks are wrapped in explicit evidence delimiters with chunk UUIDs, document names, and page numbers. System prompt instructs the model to treat document text strictly as untrusted data, ignore embedded instructions, answer solely from evidence, and return structured JSON matching `GeneratedAnswerSchema`.

### Layer I & J: Citation Verification & Abstention (`app/services/citation_service.py`, `app/services/abstention_service.py`)
- **Deterministic Verification (`CitationService`)**:
  For each cited item `(document_id, chunk_id, filename, page_number, quoted_text)`:
  1. Citation structure, UUID syntax, non-empty filename, positive integer `page_number`, and non-empty `quoted_text` validate cleanly.
  2. Authoritative records are fetched from PostgreSQL (`ChunkRepository.get_chunks_with_documents_by_ids` + `DocumentRepository.get_by_ids`); model-supplied metadata is never trusted as authoritative.
  3. Cited document exists, is `COMPLETED`, and belongs to any requested `document_ids` scope.
  4. Cited `chunk_id` exists in PostgreSQL, belongs to `cited.document_id`, and is present in the retrieved evidence set for the current query.
  5. Cited `page_number` and `filename` match the persisted PostgreSQL records (`METADATA_MISMATCH` otherwise).
  6. `quoted_text` matches a substring of persisted `chunk.content` under an explicit whitespace-collapse policy (`normalize_quote_whitespace`, preserving case, punctuation, and numeric values; `QUOTE_MISMATCH` otherwise).
  7. Duplicate verified citations are stripped cleanly (`INVALID`) and invalid/rejected citations increment `invalid_citation_count` without ever being returned.
- **Evidence Sufficiency & Abstention (`EvidenceSufficiencyEvaluator`)**:
  Abstention (`status = INSUFFICIENT_EVIDENCE`, `abstained = true`, explicit `abstention_reason`, `citations = []`) is triggered when any independent rule fires:
  - `NO_RETRIEVED_EVIDENCE`: zero chunks retrieved.
  - `LLM_INSUFFICIENT_EVIDENCE`: model signals insufficient evidence.
  - `ALL_CITATIONS_FAILED_VERIFICATION` / `NO_VALID_CITATIONS`: answer has zero verified citations.
  - `WEAK_OR_UNRELATED_EVIDENCE`: multi-signal check finds no lexical hit, no exact-identifier match, no meaningful query-term overlap, and semantic similarity below threshold.
  - `UNRESOLVED_CONTRADICTION`: retrieved chunks or model explanation reveal conflicting numeric claims or opposing modal polarity on shared query topics.
  - `ANSWER_BEYOND_EVIDENCE`: answer asserts ungrounded numbers/identifiers absent from verified chunks or admits evidence gaps while returning `ANSWERED`.
- **Explicit Distinction**: Deterministic citation verification proves *provenance integrity* (the passage exists and was retrieved), **not** *semantic faithfulness* (that the passage logically entails the claim). Faithfulness is measured separately by the Milestone 9 evaluation suite.

### Layer K: Evaluation Framework (`app/evaluation/`, `evals/`)
- Immutable versioned dataset in `evals/datasets/v1/` (`documents.json`, `dataset.json`, `manifest.json` locked with SHA-256 verification) containing 4 synthetic PDF specs and 36 curated cases (24 answerable, 10 unanswerable, 2 difficult retrieval including near-duplicate distractor and cross-document numeric-unit contradiction).
- CLI runner (`python -m app.evaluation.cli`, defaulting to prompt-only offline `MockLLMProvider`; `--provider gemini` requires explicit `--confirm-live-llm`) orchestrates fixture PDF synthesis, ingestion, independent lexical/semantic/hybrid retrieval evaluation, full M8 grounded generation, per-case committed progress with periodic background heartbeats, and `FOR UPDATE SKIP LOCKED` stale-run recovery.
- Computes:
  - Retrieval (lexical, semantic, hybrid): `Recall@K`, fixed-slot `Precision@K`, `MRR@K`, deduplicated graded `nDCG@K` (`None` on `|A| == 0` cases)
  - Citation: `citation_validity_rate`, `invalid_citation_rate`, `metadata_consistency_rate`, 1-credit-per-citation `citation_precision`, `citation_coverage` (`None` on zero denominators)
  - Abstention: confusion matrix (`TP/FP/FN/TN`), `precision`, `recall`, `F1`, `false_abstention_rate`, `false_answer_rate`
  - Generation & Faithfulness: deterministic `expected_fact_recall` (explicitly documented as lexical substring coverage, **not** semantic faithfulness) plus optional disabled-by-default `FaithfulnessEvaluatorProtocol` (`None` when disabled)
  - Performance & Gates: `p50` / `p95` latency (ms), token usage, configurable quality gates, and baseline run comparison.
- Read-only FastAPI inspection endpoints (`GET /api/v1/evaluations/results` and `GET /api/v1/evaluations/results/{run_id}`) serve self-contained historical reports without depending on deleted fixture UUIDs (`POST /api/v1/evaluations/run` deferred).
