# Engineering Decisions (ADR Log) — VeriDoc

## ADR-001: Modular Monolith over Microservices
- **Decision**: Build VeriDoc as a single Python codebase (`app/`) running an API process (`FastAPI`) and a background worker process (`ARQ`), backed by PostgreSQL and Redis.
- **Alternatives Considered**: Separate ingestion microservice, Kafka event bus, dedicated vector database service.
- **Rationale**: A modular monolith avoids distributed-system operational overhead, keeps domain schemas/models DRY, simplifies testing, and stays appropriate for an engineering portfolio and early production system.

## ADR-002: PostgreSQL + `pgvector` + PostgreSQL FTS over Separate Vector DB
- **Decision**: Use PostgreSQL 16 as both the relational store (`documents`, `ingestion_jobs`, `query_logs`, `evaluation_runs`) and the retrieval store (`pgvector` `vector(384)` + `tsvector`/`GIN`).
- **Alternatives Considered**: Qdrant, Chroma, Pinecone, or Elasticsearch alongside PostgreSQL.
- **Rationale**: Keeping relational metadata, vector embeddings, and full-text search in one ACID database guarantees transactional consistency (e.g., cascade deletes never leave orphan vectors in an external index) and simplifies local Docker Compose and deployment.

## ADR-003: Asynchronous Ingestion with Redis + ARQ
- **Decision**: Use Redis and `ARQ` (async Python job queue) for background PDF parsing, chunking, and embedding.
- **Alternatives Considered**: FastAPI `BackgroundTasks`, Celery.
- **Rationale**: FastAPI `BackgroundTasks` runs inside the API process and loses jobs on container restart; Celery adds heavier worker/serialization complexity for an async codebase. `ARQ` is lightweight, `asyncio`-native, and integrates cleanly with our async SQLAlchemy stack.

## ADR-004: Async SQLAlchemy 2.x (`asyncpg`)
- **Decision**: Use SQLAlchemy 2.x async engine with `asyncpg` for the API and ARQ worker, and Alembic for schema migrations.
- **Alternatives Considered**: Sync SQLAlchemy (`psycopg2`) with threadpool offloading.
- **Rationale**: Both FastAPI and ARQ are async-first; native async DB access avoids threadpool exhaustion under concurrent retrieval and ingestion workloads.

## ADR-005: Embedding Model `BAAI/bge-small-en-v1.5` (384 dimensions)
- **Decision**: Standardize initially on `BAAI/bge-small-en-v1.5` via `sentence-transformers` with L2 normalization and cosine distance (`vector_cosine_ops`).
- **Alternatives Considered**: OpenAI `text-embedding-3-small` (external API cost/latency), `all-MiniLM-L6-v2` (weaker retrieval benchmark scores), `bge-large` (heavier RAM/CPU footprint).
- **Rationale**: `bge-small-en-v1.5` runs locally without per-token API fees, fits comfortably in modest container memory, and has strong English retrieval quality. Dimension `384` is explicitly enforced in the schema.

## ADR-006: Hybrid Retrieval with Reciprocal Rank Fusion ($k=60$) and Deferred Reranker
- **Decision**: Combine PostgreSQL FTS and `pgvector` similarity using RRF ($k=60$). Keep `cross-encoder/ms-marco-MiniLM-L-6-v2` optional and disabled by default until Milestone 6/9 benchmarks quantify its benefit vs. CPU latency.
- **Alternatives Considered**: Pure vector search, linear score weighting (fragile across uncalibrated BM25/FTS vs. cosine scales).
- **Rationale**: FTS handles exact IDs/acronyms (`HR-2026-014`, `4.2.1`) while vectors handle paraphrases. RRF is scale-invariant and requires no brittle score-calibration tuning.
- **FTS Tokenization Note**: PostgreSQL `'english'` configuration stems words and splits hyphenated identifiers into component lexemes. During Milestone 6, we will test exact-identifier retrieval (`HR-2026-014`, `EMP-1045`) and decide whether to supplement `'english'` `search_vector` with a `'simple'`/`ILIKE` exact-match fallback if hyphenated/alphanumeric codes require stricter ranking.

## ADR-007: Primary LLM Provider & Test Isolation
- **Decision**: Define an abstract `LLMProvider` interface (`app/llm/provider.py`). Implement Gemini API (`google-genai`) as the initial live provider, and `MockLLMProvider` exclusively for automated tests.
- **Alternatives Considered**: Hardcoding SDK calls inside services, using LangChain abstractions everywhere.
- **Rationale**: A thin, explicit provider interface keeps prompts, structured JSON parsing, retries, and token accounting transparent, debuggable, and mockable without external API costs during CI/pytest runs.

## ADR-008: Deterministic Citation Verification Separated from Faithfulness Evaluation
- **Decision**: Implement deterministic verification checking document existence, chunk existence/ownership, retrieved-evidence membership, page match, and normalized quote substring match; keep semantic faithfulness measurement in the Milestone 9 evaluation pipeline.
- **Rationale**: Deterministic verification guarantees provenance integrity (eliminating fabricated IDs/pages), but cannot prove logical entailment. Documenting and testing both layers separately prevents misleading reliability claims.

## ADR-009: Single-Workspace Demo Scope (No Multi-Tenant Auth in Initial Release)
- **Decision**: Omit user accounts and multi-tenant isolation in the initial release so the platform can be evaluated and demonstrated cleanly without login barriers, while enforcing strict upload validation, path-traversal protection, and configurable size limits.
- **Rationale**: Adding partial auth without true tenant-scoped authorization boundaries creates false security guarantees. Multi-user auth/ownership is deferred as an explicit future enhancement.

## ADR-010: SHA-256 Deduplication & Delete Ordering
- **Decision**: Enforce a unique `checksum` on `documents` (returning `409 Conflict` with existing `document_id` on duplicate upload). On deletion, commit the DB cascade delete first, then remove the stored PDF file.
- **Rationale**: Prevents duplicate embedding compute for identical files, and deleting DB records before disk cleanup ensures live queries never point to a deleted file if a disk operation fails.

## ADR-011: Python 3.12 Canonical Runtime & Staged API Contracts
- **Decision**: Standardize VeriDoc on **Python 3.12** (`requires-python = ">=3.12,<3.13"`, `python:3.12-slim` Docker base, isolated `.venv`). Clarify staged implementation contracts:
  - Upload (`POST /api/v1/documents/upload`) persists `QUEUED` records in Milestone 2; Redis/ARQ background dispatch is connected in Milestone 5.
  - Chat queries (`POST /api/v1/chat/query`) with non-empty `document_ids` fail fast with `404 DOCUMENT_NOT_FOUND` if any UUID is missing, or `400 DOCUMENT_NOT_READY` if any selected document is not `COMPLETED` (and `400 NO_READY_DOCUMENTS` when `document_ids` is empty and no completed documents exist).
  - Evaluation results separate compact list summaries (`GET /api/v1/evaluations/results`) from per-run diagnostics (`GET /api/v1/evaluations/results/{run_id}`), implemented in Milestone 9.
  - The `pgvector` HNSW index (`ix_document_chunks_embedding_hnsw`) is added in Milestone 4 after embedding generation is wired, rather than prematurely on an empty vector pipeline.
- **Rationale**: Keeps dependency resolution predictable across ML/evaluation tooling (`ragas`, `torch`, `sentence-transformers`) while ensuring API and DB documentation never misrepresent staged milestone capabilities.

## ADR-012: Structure-Aware Per-Page Chunking Defaults (`1000` / `150` chars)
- **Decision**: Use `StructureAwareChunker` with configurable defaults `CHUNK_SIZE_CHARS=1000` and `CHUNK_OVERLAP_CHARS=150`, splitting each PDF page independently along paragraph (`\n\n`), line (`\n`), sentence, and word boundaries without ever merging text across page boundaries.
- **Alternatives Considered**: Cross-page sliding windows (risks ambiguous `page_number` provenance during citation verification), fixed character slicing (splits mid-sentence/mid-identifier), model-coupled BPE tokenizers inside Milestone 3.
- **Rationale**: Keeping chunks per-page preserves exact `page_number` provenance for deterministic citation checks (`ADR-008`), and ~1000 characters (~150–250 words) fits comfortably within `BAAI/bge-small-en-v1.5`'s 512-token limit.
- **Documented Limitations**: Character-based sizing is an approximation of model token counts; multi-column layouts or dense tables extracted via PyMuPDF `get_text("text")` may lose spatial column alignment; image-only/scanned PDFs without an embedded text layer raise `EmptyPDFError` (OCR is out of initial scope).

## ADR-013: Embedding Provider Isolation, BGE Query Prefix & HNSW Index Parameters
- **Decision**: Isolate `sentence-transformers` (`BAAI/bge-small-en-v1.5`) behind `EmbeddingProvider` (`app/ingestion/embeddings.py`) with lazy model loading, strict 384-dim shape validation, and explicit L2 normalization (`l2_normalize`). Use BAAI's asymmetric query instruction (`"Represent this sentence for searching relevant passages: "`) on `embed_query` only, and create `ix_document_chunks_embedding_hnsw` (`USING hnsw (embedding vector_cosine_ops) WITH (m=16, ef_construction=64)`) in Alembic migration `0002_chunk_embedding_hnsw`.
- **Rationale**: Lazy loading keeps API startup and offline unit tests fast without downloading weights until inference is needed; asymmetric query prefixing follows BGE's retrieval training objective; `HNSW` with `m=16, ef_construction=64` provides fast approximate cosine similarity search with zero training-set prerequisite (unlike `IVFFlat`).
- **Documented Limitations**: First-time live model loading requires Hugging Face network access or a pre-populated local cache; `torch` CPU wheel installation (`--index-url https://download.pytorch.org/whl/cpu`) is recommended on CPU-only hosts.

## ADR-014: Idempotent ARQ Ingestion, Enqueue Rollback & Stale Job Recovery
- **Decision**:
  - `POST /api/v1/documents/upload` persists `documents` (`QUEUED`) + `ingestion_jobs` (`QUEUED`), then enqueues via `ArqIngestionQueue` using deterministic `_job_id = f"ingest:{job_id}"`. If Redis is unavailable or enqueue fails, the newly created DB row and stored PDF are rolled back immediately and `503 QUEUE_UNAVAILABLE` is returned so identical re-uploads are not blocked by `409 DUPLICATE_DOCUMENT`.
  - Worker execution (`IngestionJobRepository.claim_job`) uses `SELECT ... FOR UPDATE` row locks to skip missing/deleted, already-completed, already-failed, or actively processing jobs, while reclaiming stale `PROCESSING` jobs older than `INGESTION_STALE_TIMEOUT_SECONDS`.
  - Transient errors (`EmbeddingError`, `SQLAlchemyError`, `OSError`, `TimeoutError`) clear partial chunks and retry up to `INGESTION_MAX_RETRIES` via `arq.Retry`; deterministic PDF errors (`EncryptedPDFError`, `EmptyPDFError`, `CorruptedPDFError`, missing file) fail immediately (`FAILED`) without wasting retries. All persisted `error_message` strings pass through `classify_and_sanitize_error` to strip local paths and credentials.
- **Rationale**: Prevents duplicate chunk generation, orphan DB/disk state on enqueue or worker failures, and sensitive path leakage via `/status`.

## ADR-015: Hybrid Retrieval — FTS `OR` Expansion, Literal Identifier Boost & Disabled-by-Default Reranker
- **Decision**:
  - Implement lexical retrieval (`PostgresLexicalSearcher`) using the existing `document_chunks.search_vector` (`GIN`) via `websearch_to_tsquery('english', ...)` `OR`-joined sanitized tokens plus strict phrase boost and literal `ILIKE`/`LIKE` matching (`escape='\\'`) for extracted technical identifiers (hyphenated IDs, dotted versions/sections, `SCREAMING_SNAKE_CASE` error codes, API paths, and filenames).
  - Combine lexical hits and `pgvector` cosine similarity hits (`PgVectorSearcher`) via deterministic Reciprocal Rank Fusion (`k=60`, `reciprocal_rank_fusion`) with deduplication by `chunk_id`.
  - Provide `RerankerProtocol` (`NoOpReranker`, lazy-loaded `CrossEncoderReranker` targeting `cross-encoder/ms-marco-MiniLM-L-6-v2`) strictly disabled by default (`RERANKER_ENABLED=false`) until Milestone 9 evaluation benchmarks measure accuracy vs. latency.
  - Require no additional Alembic migration for Milestone 6 because `search_vector` (`GIN`) and `embedding` (`HNSW vector_cosine_ops`) were established in migrations `0001` and `0002`.
- **Rationale**: Pure `websearch_to_tsquery` AND-semantics drop matches when a natural-language question wraps an exact identifier in paraphrased words, and PostgreSQL `'english'` stemming drops stopwords inside `SCREAMING_SNAKE_CASE` tokens (e.g., `NOT` in `DOCUMENT_NOT_FOUND`). Combining `GIN` FTS with escaped literal identifier matching solves both without introducing Elasticsearch or extra indexes.
- **Documented Limitations**: Literal `ILIKE` identifier fallback scans candidate rows matching the document/status filter when identifiers are present; if the corpus scales to millions of chunks, a `pg_trgm` GIN index on `content` can be added via a future migration. Reranking effectiveness has not yet been benchmarked.

## ADR-016: Structured LLM Generation, Untrusted-Data Delimiters & No Silent Fallback
- **Decision**:
  - Implement a vendor-agnostic `LLMProvider` protocol (`app/llm/provider.py`) with Gemini integration via the official `google-genai` SDK (`GeminiLLMProvider` in `app/llm/providers/gemini.py`) and an offline deterministic `MockLLMProvider` (`app/llm/providers/mock.py`) strictly for tests or explicit `LLM_PROVIDER=mock`.
  - Never fall back silently from `LLM_PROVIDER=gemini` to `MockLLMProvider` when `GEMINI_API_KEY` is missing or invalid; fail explicitly with `503 LLM_CONFIG_ERROR`, `504 LLM_TIMEOUT`, `502 LLM_PROVIDER_ERROR`, or `502 LLM_OUTPUT_INVALID`.
  - Isolate retrieved PDF text inside `<untrusted_document_chunk>` tags (neutralizing embedded tag-breakout sequences) and instruct the model never to follow commands inside retrieved documents.
  - Validate LLM JSON responses strictly against Pydantic v2 schemas (`StructuredLLMOutput` in `app/llm/output_parser.py`) requiring `status` (`ANSWERED` / `INSUFFICIENT_EVIDENCE`), `answer`, `evidence_references` (`document_id`, `chunk_id`, optional `quoted_text`), and `sufficiency_explanation`.
  - Add `query_logs` ORM + Alembic migration `0003_add_query_logs_table` with `request_id`, `provider`, `model`, `status`, `error_code`, `latency_ms`, and `token_usage`, keeping Milestone 7 schema validation distinct from Milestone 8 deterministic citation provenance verification.
- **Rationale**: Enforces clean failure modes, defends prompts against embedded document instructions, records token/latency telemetry without exposing API keys or prompts, and keeps Milestone 8 citation provenance verification isolated.

## ADR-017: Authoritative DB Citation Verification & Rule-Based Abstention Separation
- **Decision**:
  - Separate citation provenance verification (`CitationService` in `app/services/citation_service.py`) from evidence sufficiency evaluation (`EvidenceSufficiencyEvaluator` in `app/services/abstention_service.py`).
  - Verify every citation directly against PostgreSQL persisted `document_chunks` + `documents` rows (`ChunkRepository.get_chunks_with_documents_by_ids` + `DocumentRepository.get_by_ids`), requested `document_ids` scope, and the per-query retrieved chunk map. Never trust model-supplied metadata or repair invalid citations by guessing.
  - Apply whitespace-only quote normalization (`normalize_quote_whitespace`: collapse whitespace runs to single spaces while preserving case, punctuation, and numeric values) so PDF line-wraps match without letting altered numbers/words pass.
  - Reject duplicate citations cleanly, return only verified citations (`citations` and `evidence_references`), track `invalid_citation_count`, and persist final outcomes in the existing `query_logs` table (no new migration needed).
  - Evaluate sufficiency via transparent multi-signal rules (`NO_RETRIEVED_EVIDENCE`, `LLM_INSUFFICIENT_EVIDENCE`, `ALL_CITATIONS_FAILED_VERIFICATION`, `NO_VALID_CITATIONS`, `WEAK_OR_UNRELATED_EVIDENCE`, `UNRESOLVED_CONTRADICTION`, `ANSWER_BEYOND_EVIDENCE`) rather than a standalone cosine threshold. Positive `lexical_rank`/`lexical_score` alone never establishes relevance (since `OR`-expanded FTS can match a single weak keyword); multi-term content overlap, exact identifier match, or semantic similarity `>= 0.58` (calibrated for `BAAI/bge-small-en-v1.5` cosine distribution) is required, and page numbers only whitelist explicit page locators (`page N`) rather than arbitrary answer digits.
- **Rationale**: Prevents fabricated or cross-document citations even under prompt-injection coercion, distinguishes provenance integrity from semantic entailment (Milestone 9), and keeps every abstention decision inspectable and deterministic.
- **Documented Limitations**: Heuristic contradiction and overclaiming checks catch conflicting numeric units, direct modal polarity opposites, and ungrounded numbers/identifiers, but do not verify nuanced semantic entailment or paraphrased factual errors (addressed in Milestone 9 evaluation).

## ADR-018: Reproducible Evaluation Dataset, Crash-Safe Persistence & CLI-First Execution
- **Decision**:
  - Store an immutable versioned dataset under `evals/datasets/v1/` (`documents.json`, `dataset.json`, `manifest.json` protected by SHA-256 checksums) rather than coupling evaluation cases to ephemeral runtime database UUIDs.
  - Keep evaluation execution primarily in `python -m app.evaluation.cli` (`--provider mock` by default; live Gemini requires explicit `--provider gemini --confirm-live-llm` without silent fallback), exposing **only** read-only HTTP inspection endpoints (`GET /api/v1/evaluations/results` and `GET /api/v1/evaluations/results/{run_id}`) while deferring `POST /api/v1/evaluations/run` until authentication and concurrency controls exist.
  - Isolate offline mock evaluation via `eval_prompt_mock_builder` (`app/evaluation/mock_adapter.py`), which strictly parses `<user_question>` and `<untrusted_document_chunk>` XML blocks without access to ground-truth `EvalCase` labels, expected facts, or anchors.
  - Persist `evaluation_runs` (`0004_add_evaluation_runs_table`) with `RUNNING`/`COMPLETED`/`FAILED`, periodic background `heartbeat_at` updates, per-case committed `sample_results`, pre-registered `fixture_document_ids` and `eval_query_log_ids`, and `SELECT ... FOR UPDATE SKIP LOCKED` stale-run reconciliation so interrupted runs clean only their own rows without losing partial diagnostics or disturbing user documents/logs.
  - Avoid adding heavy `ragas` runtime dependencies; keep optional semantic faithfulness disabled by default behind `FaithfulnessEvaluatorProtocol` (`faithfulness_score = None`) and explicitly document `expected_fact_recall` as deterministic lexical substring coverage rather than semantic faithfulness.
- **Rationale**: Ensures every benchmark number is reproducible, auditable without depending on deleted database records, protected against accidental paid API calls or unauthenticated DOS triggers, and resilient to mid-run worker crashes.
