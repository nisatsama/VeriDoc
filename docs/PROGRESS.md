# Progress Log — VeriDoc

## Current Status
- **Active Phase**: Milestone 11 Complete (Awaiting Approval for Milestone 12)
- **Branch**: `main`
- **Implemented Code**: Foundation package (`app/`), Alembic migrations (`0001`, `0002` HNSW, `0003` `query_logs`, `0004` `evaluation_runs`), SQLAlchemy ORM models, Document Management API (`/api/v1/documents`), PyMuPDF parser, structure-aware chunker, `BAAI/bge-small-en-v1.5` embedder, repositories (`DocumentRepository`, `ChunkRepository`, `IngestionJobRepository`, `QueryRepository`, `EvaluationRepository`), `IngestionPipeline`, `IngestionService`, Redis/ARQ worker (`app/workers/`), hybrid retrieval (`app/retrieval/` + `RetrievalService`), grounded LLM layer (`app/llm/`, `GenerationService`, `POST /api/v1/chat/query`), deterministic citation verification (`CitationService`), evidence sufficiency & abstention (`EvidenceSufficiencyEvaluator`), reproducible evaluation framework (`app/evaluation/`, `evals/datasets/v1/`, `EvaluationService`, CLI runner, read-only `/api/v1/evaluations/results` endpoints), decoupled Streamlit frontend (`frontend/` + `veridoc-frontend` Docker service), GitHub Actions CI workflows (`.github/workflows/ci.yml`, `.github/workflows/model-integration.yml`), and comprehensive unit/integration/E2E/security tests (`tests/`).

---

## Milestone History

### Milestone 11 — Testing, Security & Documentation Hardening
- **Status**: Completed (Awaiting Approval for Milestone 12)
- **Date**: 2026-12-10
- **Summary**:
  - Normalized pytest markers across the entire test suite (`unit`, `integration`, `model_integration` registered in `pyproject.toml`), adding `@pytest.mark.unit` to all 16 evaluation unit tests and isolating Hugging Face BGE model tests (`test_hybrid_retrieval_with_real_bge_embeddings_in_postgres`, `test_full_v1_evaluation_with_real_pgvector_fts_and_isolation`) under `@pytest.mark.model_integration` alongside deterministic integration helpers.
  - Enforced strict isolation guards in `tests/integration/conftest.py` (`assert_isolated_test_database` requiring database `veridoc_test`; `assert_isolated_test_redis` requiring Redis DB `15`; `get_test_redis_url` wired into Redis integration tests) before any destructive setup, truncation, Alembic round-trip, or Redis flush runs.
  - Added security, validation, and frontend error-path tests (`tests/unit/test_security_and_validation.py` covering CORS allow/block policy, `_resolve_request_id` CRLF/unsafe header rejection, `ChatQueryRequest` 422 bounds, `JsonLogFormatter` fake-secret/sensitive-text redaction via `caplog`, and isolation guard unit checks; expanded `tests/unit/test_frontend_workflows.py` `AppTest` coverage for `503 LLM_CONFIG_ERROR` and `409` duplicate upload handling).
  - Added evaluation API boundary integration coverage (`test_evaluation_api_boundaries_filters_pagination_and_404` in `tests/integration/test_evaluation_pipeline.py`) and built a true API-to-worker E2E integration suite (`tests/integration/test_e2e_workflow.py`) driving FastAPI + `VeriDocAPIClient` + real PostgreSQL `veridoc_test` + live Redis DB `15` + real in-process `arq.worker.Worker` (with explicit `asyncio.Event` startup readiness gating, `PyMuPDFParser`, `StructureAwareChunker`, deterministic 384-dim embeddings, `MockLLMProvider`, provenance citation & abstention verification, cascade deletion verification, and encrypted/empty PDF cleanup).
  - Added `.github/workflows/ci.yml` (offline CI with `HF_HUB_OFFLINE=1`, Ruff checks, `docker compose config -q`, marker parity verification, `-m unit`, Alembic round-trip, and `-m "integration and not model_integration"` against `pgvector/pgvector:pg16` + `redis:7-alpine`) and `.github/workflows/model-integration.yml` (manual + weekly scheduled `-m model_integration` workflow with HF caching).
  - Rewrote [docs/TESTING.md](TESTING.md) with verified Windows PowerShell 5.1 vs. Linux Docker commands, reconciled stale routes/schemas in [docs/API_SPECIFICATION.md](API_SPECIFICATION.md) (deferred `GET /api/v1/chat/history` and actual `EvaluationRunDetailResponse`), and updated [docs/DEVELOPMENT_ROADMAP.md](DEVELOPMENT_ROADMAP.md) and [README.md](../README.md).
- **Tests & Checks Run**:
  - Marker parity check (inside isolated `veridoc-test-runner:tmp`): `all=150`, `unit_dir=120 == unit_mark=120`, `int_dir=30 == int_mark=30`, `int_det=28 + model_int=2 == 30`, `union=150 == all=150`.
  - Offline unit tests (`pytest tests/unit -m unit`, `HF_HUB_OFFLINE=1`): `120 passed`, `0 failed`, `0 skipped` (`26.34s`).
  - Offline deterministic integration tests (`pytest tests/integration -m "integration and not model_integration"`, `HF_HUB_OFFLINE=1`, including Alembic `upgrade/downgrade/upgrade` and ARQ worker E2E): `28 passed`, `0 failed`, `0 skipped`, `2 deselected` (`13.68s`).
  - Model integration tests (`pytest tests/integration -m model_integration` with `veridoc_hf_cache`): `2 passed`, `0 failed`, `0 skipped`, `28 deselected` (`44.99s`).
  - Full combined suite (`pytest` in Linux Docker): **`150 passed`**, `0 failed`, `0 skipped` (`62.94s`).
  - Windows host native checks: `.venv\Scripts\pytest.exe --noconftest tests/unit/test_frontend_api_client.py tests/unit/test_frontend_workflows.py` (`15 passed` in `10.75s`), `ruff check app frontend tests migrations` (`All checks passed!`), `ruff format --check app frontend tests migrations` (`129 files already formatted`), `docker compose config -q` (passed), and YAML validation on both GitHub Actions workflows.
  - Docker runtime verified (`veridoc-api`, `veridoc-worker`, `veridoc-postgres`, `veridoc-redis`, `veridoc-frontend` all `healthy`, `alembic current == 0004_add_evaluation_runs_table (head)`, M9 run `5e130cb7-1bdb-4478-bf77-90738936f80f` intact, ShelfSense/HookForge containers untouched).
- **Known Limitations / Notes**:
  - Windows hosts lacking Microsoft Visual C++ `msvcp140.dll` cannot import `pymupdf` (`fitz`) directly in host `.venv`; full backend/E2E pytest verification runs cleanly in Linux/Docker or CI `ubuntu-latest`.
  - GitHub Actions workflow execution is validated syntactically and mirrors verified local Docker/pytest steps, pending live run on GitHub-hosted runners after push.
  - Citation verification tests prove deterministic provenance/quote traceability and abstention handling, **not** semantic entailment or live Gemini accuracy (automated suites mock LLM calls via `MockLLMProvider`).

### Milestone 10 — Streamlit Frontend
- **Status**: Completed (`348ea61`)
- **Date**: 2026-12-05
- **Summary**:
  - Created decoupled `frontend/` Python package with `FrontendSettings` (`frontend/config.py`), typed exception hierarchy (`frontend/exceptions.py`), Pydantic v2 client DTOs (`frontend/models.py`), display/metric formatting (`frontend/formatting.py`), client-side PDF validation (`frontend/validation.py`), and `httpx`-backed `VeriDocAPIClient` (`frontend/api_client.py`) consuming strictly existing FastAPI endpoints.
  - Built Streamlit application entry point (`frontend/app.py`) with sidebar navigation and live connectivity readout across four screens:
    - **Dashboard** (`frontend/pages/dashboard.py`): `/health` readiness (`API`, `PostgreSQL / pgvector`, `Redis`), backend-derived document counts, and recent documents table.
    - **Document Library** (`frontend/pages/documents.py` + `frontend/components/status_badge.py`): PDF validation & upload (`202 QUEUED`), listing + status filtering, detailed metadata and job error inspection, bounded status polling (`poll_document_until_terminal`, halting on `COMPLETED`/`FAILED`), and confirmation-gated deletion.
    - **Ask Documents** (`frontend/pages/chat.py` + `frontend/components/citation_panel.py`): scope selection (`Selected document(s)` or `All completed documents`), `top_k`/reranker options, session-scoped chat history, verified citation cards (`filename`, `page_number`, `quoted_text`, `document_id`, `chunk_id`, missing-metadata warning guard, `invalid_citation_count` notice), supporting retrieved evidence chunks, and explicit abstention banners (never presented as application errors or retried blindly).
    - **Evaluation Dashboard (Read-Only)** (`frontend/pages/evaluation.py`): reads `GET /api/v1/evaluations/results` summaries (`status`, `dataset_version`, case counts, retrieval/citation/abstention/latency metrics, explicit `"Not measured"` for `faithfulness_score=null`) without execution triggers or ground-truth exposure.
  - Added dedicated lightweight `frontend/Dockerfile`, integrated `veridoc-frontend` into `docker-compose.yml` (internal Docker DNS `BACKEND_BASE_URL=http://api:8000`, exposed `${FRONTEND_PORT:-8501}:8501`, `/_stcore/health` check), updated `.env.example` and `[project.optional-dependencies] frontend` in `pyproject.toml`.
  - Added comprehensive frontend tests: API client/validation/polling unit tests (`tests/unit/test_frontend_api_client.py`), Streamlit `AppTest` workflow tests covering `frontend/app.py` (`tests/unit/test_frontend_workflows.py`), and live FastAPI + PostgreSQL/`pgvector` client integration tests (`tests/integration/test_frontend_integration.py`).
- **Tests & E2E Checks Run**:
  - Full combined `pytest` in isolated container (`python:3.12` + `.[dev,frontend]`): **`140 passed`**, `0 failed`, `0 skipped` (`113` unit tests including `13` frontend unit/AppTest tests + `27` live PostgreSQL/pgvector/Redis integration tests including `test_frontend_integration.py` using `MockLLMProvider`).
  - `ruff check app frontend tests migrations` and `ruff format --check app frontend tests migrations`: passed cleanly (`127` files formatted).
  - Live Docker stack verification: `veridoc-api`, `veridoc-worker`, `veridoc-postgres`, `veridoc-redis`, and `veridoc-frontend` all healthy; `http://localhost:8501/` and `/_stcore/health` returned `200`; live container-to-container E2E workflow (`veridoc-frontend` → `http://api:8000`) verified `/health`, synthetic PDF upload (`QUEUED`), async ARQ ingestion to `COMPLETED` (`1` page), clean `503 LLM_CONFIG_ERROR` handling, M9 run `5e130cb7-1bdb-4478-bf77-90738936f80f` retrieval, deletion cleanup (`0` remaining docs), and live `AppTest` rendering across all 4 UI screens.
- **Known Limitations / Notes**:
  - `GET /api/v1/chat/history` is not implemented in the backend (`app/api/v1/chat.py`), so Q&A history in **Ask Documents** is browser-session-scoped (`st.session_state`) and does not persist across page reloads.
  - Authentication/RBAC remains deferred; no frontend-only auth was added.
  - Quality-gate check details (`quality_gates`) are displayed when present in persisted run metrics; CLI `--enforce-gates` results that were not embedded inside `metrics` show an informational notice rather than duplicating backend gate logic on the frontend.
  - Interactive Chrome DevTools click-through was unavailable (`DevToolsActivePort` not active on host), and live Gemini Q&A answer + live citation display against Compose `veridoc-api` requires setting `GEMINI_API_KEY` (unset on host, returning `503 LLM_CONFIG_ERROR`); citation/abstention UI and backend integration were verified via `AppTest` and `test_frontend_integration.py` with `MockLLMProvider`.

### Milestone 9 — Evaluation Framework
- **Status**: Completed (Pushed to `origin/main` in `4317cf2`)
- **Date**: 2026-12-04
- **Summary**:
  - Added versioned synthetic evaluation dataset `v1` (`evals/datasets/v1/manifest.json`, `evals/datasets/v1/documents.json`, `evals/datasets/v1/dataset.json`) comprising 4 synthetic policy/engineering documents and 36 labeled cases (answerable, unanswerable, contradiction, and edge categories) with SHA-256 integrity hashing and stable `doc_key`/`anchor_id` ground truth.
  - Implemented deterministic metric calculators and quality-gate evaluation (`app/evaluation/metrics.py`, `app/evaluation/gates.py`) covering retrieval (`Recall@K`, `Precision@K`, `MRR@K`, `NDCG@K` for hybrid, semantic, and lexical channels), citation provenance (`citation_validity_rate`, `invalid_citation_rate`, `metadata_consistency_rate`, `citation_precision`, `citation_coverage`), abstention (`precision`, `recall`, `f1`, `false_abstention_rate`, `false_answer_rate`), `expected_fact_recall`, and operational latency/token metrics (`mean_latency_ms`, `p50_latency_ms`, `p95_latency_ms`).
  - Added Alembic migration `0004_add_evaluation_runs_table` (`migrations/versions/0004_add_evaluation_runs_table.py`), `EvaluationRun` ORM model (`app/db/models/evaluation_run.py`), and `EvaluationRepository` (`app/repositories/evaluation_repository.py`) with active-run concurrency guards, `heartbeat_at` tracking, stale-run recovery (`mark_stale_runs_failed`), incremental committed per-case persistence, structured `failure_summary`, and self-contained historical `sample_results` independent of deleted fixture UUIDs.
  - Implemented `EvaluationRunner` (`app/evaluation/evaluator.py`), `EvaluationService` (`app/services/evaluation_service.py`), deterministic dataset mock adapter (`app/evaluation/mock_adapter.py`), CLI execution entry point (`python -m app.evaluation.cli` in `app/evaluation/cli.py`), and run-scoped cleanup of temporary evaluation `documents`, stored PDFs, and `query_logs`.
  - Exposed read-only evaluation endpoints (`GET /api/v1/evaluations/results`, `GET /api/v1/evaluations/results/{run_id}` in `app/api/v1/evaluations.py` and `app/schemas/evaluation.py`); deferred any `POST` evaluation execution endpoint pending API authentication and rate limiting, keeping the CLI as the sole execution interface.
  - Refined `EvidenceSufficiencyEvaluator._has_unresolved_contradiction` in `app/services/abstention_service.py` to compare numeric and modal-polarity claims at aligned clause scope with subject-overlap filtering (eliminating false abstentions on unrelated clauses sharing domain vocabulary while preserving aligned contradiction detection), and expanded regression unit and integration coverage.
  - Added evaluation unit tests (`tests/unit/test_evaluation_dataset.py`, `tests/unit/test_evaluation_metrics.py`, `tests/unit/test_evaluation_runner.py`, expanded `tests/unit/test_abstention.py`) and integration tests (`tests/integration/test_evaluation_pipeline.py`, updated `tests/integration/test_chat_query.py`, `tests/integration/test_migrations.py`).
- **Benchmark & Checks Run**:
  - **CLI Benchmark (`v1`, Run ID `5e130cb7-1bdb-4478-bf77-90738936f80f`)**: `docker compose exec -T api python -m app.evaluation.cli --dataset-version v1 --top-k 5 --enforce-gates` (with `provider=mock`, `model=mock-eval-v1`, `embedding_model=BAAI/bge-small-en-v1.5`, `use_reranker=false`, `faithfulness_enabled=false`):
    - Completed `36/36` cases (`0` failed); all 8 quality gates passed (CLI exit `0`).
    - Abstention: `false_abstention_rate=0.0` (`0%`, `fp=0, tn=25`), `false_answer_rate=0.0` (`0%`, `fn=0, tp=11`), `precision=1.0`, `recall=1.0`, `f1=1.0`.
    - Citations & facts: `citation_validity_rate=1.0` (`28/28` verified, `0` invalid), `metadata_consistency_rate=1.0`, `expected_fact_recall=1.0`.
    - Hybrid retrieval (`top_k=5`, `eligible_cases=26`): `recall_at_k=1.0`, `mrr_at_k=1.0`, `ndcg_at_k=0.998613`, `precision_at_k=0.215385`.
    - Operational telemetry: `mean_latency_ms=202.75`, `p50_latency_ms=175.5`, `p95_latency_ms=315.75`, `total_tokens=5940`.
    - Semantic faithfulness: **`faithfulness_score=null`** (optional LLM/semantic faithfulness evaluation is disabled by default; semantic faithfulness was not measured).
  - **Automated Tests (verified in an isolated Linux container matching declared dependencies, as Windows host `.venv` lacks `msvcp140.dll` for PyMuPDF)**:
    - `pytest tests/unit`: `100 passed`, `0 failed`, `0 skipped`.
    - `pytest tests/integration`: `26 passed`, `0 failed`, `0 skipped` (against live PostgreSQL/`pgvector` and Redis).
    - Full `pytest` combined suite: `126 passed`, `0 failed`, `0 skipped`.
  - **Lint & Formatting**:
    - `ruff check app tests migrations` and `ruff format --check app tests migrations`: passed cleanly (`108` files formatted).
- **Known Limitations / Notes**:
  - Run `5e130cb7-1bdb-4478-bf77-90738936f80f` measures behavior on the 4-document, 36-case synthetic `v1` corpus using the deterministic `mock` LLM adapter (`mock-eval-v1`). These synthetic benchmark results validate retrieval/verification/abstention pipeline wiring and regression baselines, and **do not** constitute production guarantees on unseen real-world PDFs or live LLM providers.
  - `faithfulness_score` remains `null` because semantic LLM faithfulness scoring is disabled by default and was not measured.

### Milestone 8 — Citation Verification & Evidence-Based Abstention
- **Status**: Completed (Pushed to `origin/main`; clause-scoped contradiction refinement verified in Milestone 9)
- **Date**: 2026-12-03
- **Commit**: `9b1fa9eaa52042286335be095cd3c384f635d3b7` (`9b1fa9e`) and `62341a76abb1c7430b3a453f754b5f5ea592e3ab` (`62341a7`)
- **Summary**:
  - Added `CitationVerificationStatus` (`VALID`, `INVALID`, `NOT_RETRIEVED`, `METADATA_MISMATCH`, `QUOTE_MISMATCH`) in `app/core/constants.py` and authoritative persisted chunk+document lookup (`ChunkRepository.get_chunks_with_documents_by_ids` / `PersistedChunkRecord`) in `app/repositories/chunk_repository.py`.
  - Extended `EvidenceReference` (`filename`, `page_number`), grounded prompt instructions (`app/llm/prompts.py`), and `MockLLMProvider` (`app/llm/providers/mock.py`) to include complete citation metadata while keeping strict Pydantic validation (`app/llm/output_parser.py`).
  - Implemented `CitationService` (`app/services/citation_service.py`) to verify document existence/completion, chunk existence/ownership, retrieved-set membership, requested document scope, persisted page number and filename, documented whitespace-only quote normalization (`normalize_quote_whitespace`), malformed/missing metadata rejection, and duplicate citation stripping.
  - Implemented independent `EvidenceSufficiencyEvaluator` (`app/services/abstention_service.py`) evaluating `NO_RETRIEVED_EVIDENCE`, `LLM_INSUFFICIENT_EVIDENCE`, `ALL_CITATIONS_FAILED_VERIFICATION`, `NO_VALID_CITATIONS`, `WEAK_OR_UNRELATED_EVIDENCE` (ensuring `lexical_rank`/`lexical_score` alone cannot establish relevance), `UNRESOLVED_CONTRADICTION`, and `ANSWER_BEYOND_EVIDENCE` (allowing page numbers only as explicit page locators).
  - Integrated citation verification and abstention into `GenerationService` (`app/services/generation_service.py`), `app/schemas/chat.py` (`citations`, `abstention_reason`, `metadata.invalid_citation_count`), `app/api/dependencies.py`, and `query_logs` persistence without requiring a new migration.
  - Added comprehensive unit tests (`tests/unit/test_citation_verification.py`, `tests/unit/test_abstention.py`) including database error propagation, superficial lexical matches, and page-locator boundary tests, plus PostgreSQL + pgvector integration tests (`tests/integration/test_chat_query.py`).
- **Tests & Checks Run**:
  - `pytest`: 103 passed, 0 failed, 0 skipped (81 unit tests + 22 live PostgreSQL/pgvector/Redis integration tests, using mocked LLM calls).
  - `ruff check app tests migrations` and `ruff format --check app tests migrations`: passed cleanly across 91 files.
- **Known Limitations / Notes**:
  - Deterministic citation verification proves source provenance (document, chunk, scope, metadata, retrieved status, normalized quote), **not** semantic entailment; faithfulness evaluation belongs to Milestone 9.
  - Heuristic contradiction and overclaiming checks catch conflicting numeric units, direct modal polarity opposites, and ungrounded identifiers/numbers, rather than arbitrary semantic paraphrasing.

### Milestone 7 — LLM Generation
- **Status**: Completed (Pushed to `origin/main`)
- **Date**: 2026-12-02
- **Commit**: `8431d05d32c3cf9d88b7ca793ea2d26e77a4cf38` (`8431d05`)
- **Summary**:
  - Pinned `google-genai==2.8.0` in `pyproject.toml` and installed into the Python 3.12 `.venv`.
  - Added LLM settings (`llm_provider`, `gemini_api_key`, `gemini_model`, `llm_temperature`, `llm_max_output_tokens`, `llm_timeout_seconds`) in `app/core/config.py`, `.env.example`, and `docker-compose.yml`, plus `LLM_CONFIG_ERROR`, `LLM_PROVIDER_ERROR`, `LLM_TIMEOUT`, and `LLM_OUTPUT_INVALID` error codes/exceptions in `app/core/`.
  - Implemented `QueryLog` ORM model (`app/db/models/query_log.py`), Alembic migration `0003_add_query_logs_table` (`migrations/versions/0003_add_query_logs_table.py`), and `QueryRepository` (`app/repositories/query_repository.py`).
  - Implemented vendor-agnostic `LLMProvider` (`app/llm/provider.py`), Gemini SDK backend (`GeminiLLMProvider` in `app/llm/providers/gemini.py`), offline deterministic `MockLLMProvider` (`app/llm/providers/mock.py`), untrusted-data delimited prompt builders (`app/llm/prompts.py`), and strict Pydantic v2 structured JSON output validation (`app/llm/output_parser.py`).
  - Implemented `GenerationService` (`app/services/generation_service.py`), chat Pydantic schemas (`app/schemas/chat.py`), dependency wiring (`app/api/dependencies.py`), and `POST /api/v1/chat/query` (`app/api/v1/chat.py`) with `X-Request-ID` correlation, token/latency logging, and safe error handling without silent mock fallback or secret leakage.
  - Added unit tests (`tests/unit/test_llm.py`), updated migration tests (`tests/integration/test_migrations.py`), and added live PostgreSQL + pgvector chat integration tests (`tests/integration/test_chat_query.py`).
- **Tests & Checks Run**:
  - `alembic upgrade head`: applied `0003_add_query_logs_table` cleanly on local Docker PostgreSQL (`localhost:5434`).
  - `pytest`: 88 passed, 0 failed, 0 skipped (68 unit tests + 20 live PostgreSQL/pgvector/Redis integration tests, using mocked/stubbed LLM calls without requiring a live API key).
  - `ruff check app tests migrations` and `ruff format --check app tests migrations`: passed cleanly across 87 files.
- **Known Limitations / Notes**:
  - Deterministic citation provenance verification against database metadata/chunk text and final abstention policy remain deferred to Milestone 8.
  - `MockLLMProvider` is strictly for automated tests or explicit `LLM_PROVIDER=mock`; `LLM_PROVIDER=gemini` with a missing or invalid `GEMINI_API_KEY` fails explicitly (`503 LLM_CONFIG_ERROR`).

### Milestone 6 — Hybrid Retrieval
- **Status**: Completed (Pushed to `origin/main`)
- **Date**: 2026-12-02
- **Commit**: `df8cbd886b3d7f3f15532fddb7f037e7253e3edc` (`df8cbd8`)
- **Summary**:
  - Added retrieval settings (`retrieval_top_k=5`, `retrieval_candidate_k=20`, `retrieval_rrf_k=60`, `reranker_enabled=false`, `reranker_model_name`) and `DOCUMENT_NOT_READY` / `NO_READY_DOCUMENTS` error codes in `app/core/`.
  - Extended `DocumentRepository` with `get_by_ids` and `count_by_status` for ADR-011 document-scope validation.
  - Implemented PostgreSQL lexical retrieval (`PostgresLexicalSearcher` in `app/retrieval/keyword_search.py`) combining `search_vector` (`GIN`) `websearch_to_tsquery` OR + strict phrase ranking with escaped `ILIKE`/`LIKE` exact-identifier boosts (`HR-2026-014`, `4.2.1`, `DOCUMENT_NOT_FOUND`, `/api/v1/documents/upload`, `hr_policy_2026.pdf`).
  - Implemented semantic retrieval (`PgVectorSearcher` in `app/retrieval/vector_search.py`), deterministic Reciprocal Rank Fusion (`reciprocal_rank_fusion` in `app/retrieval/fusion.py`), optional disabled-by-default reranker interface (`RerankerProtocol`, `NoOpReranker`, `CrossEncoderReranker` in `app/retrieval/reranker.py`), and `RetrievalService` (`app/services/retrieval_service.py`).
  - Confirmed no new Alembic migration was required (`search_vector` GIN and `embedding` HNSW indexes already exist from `0001` and `0002`).
  - Added unit tests (`tests/unit/test_retrieval.py`) and live PostgreSQL FTS + `pgvector` integration tests (`tests/integration/test_hybrid_retrieval.py`).
- **Tests & Checks Run**:
  - `pytest`: 68 passed, 0 failed, 0 skipped (50 unit tests + 18 live PostgreSQL/Redis integration tests, including exact-identifier vs. paraphrase retrieval and cached `BAAI/bge-small-en-v1.5` hybrid queries).
  - `ruff check app tests migrations` and `ruff format --check app tests migrations`: passed.
- **Known Limitations / Notes**:
  - `CrossEncoderReranker` remains disabled by default (`reranker_enabled=false`) and unbenchmarked until Milestone 9 evaluation metrics are collected.
  - LLM generation, grounded prompts, citations, abstention, and `/api/v1/chat/query` are scheduled for Milestones 7–8.

### Milestone 5 — Asynchronous Ingestion
- **Status**: Completed (Pushed to `origin/main`)
- **Date**: 2026-12-02
- **Commit**: `37b3f5a5b96e7a915b741f3822ce04139cc442fb` (`37b3f5a`)
- **Summary**:
  - Added `arq==0.28.0` and `redis==5.3.1` to `pyproject.toml` and installed into `.venv`.
  - Updated `docker-compose.yml` to add `redis` (`redis:7-alpine`) and `worker` (`arq app.workers.worker.WorkerSettings` with `arq --check` healthcheck, shared `veridoc_storage`, and `veridoc_hf_cache`), and updated `Dockerfile` (`HF_HOME=/app/.cache/huggingface`).
  - Extracted filename sanitization and path-traversal guards into `app/core/security.py` to keep service dependencies acyclic.
  - Implemented `IngestionPipeline` (`app/ingestion/pipeline.py`), `IngestionJobRepository` (`app/repositories/ingestion_repository.py`), `IngestionService` (`app/services/ingestion_service.py`), and `app/workers/` (`queue.py`, `tasks.py`, `worker.py`).
  - Wired `POST /api/v1/documents/upload` to Redis/ARQ enqueueing (with DB + file rollback and `503 QUEUE_UNAVAILABLE` on enqueue failure) and `GET /health` to live PostgreSQL + Redis probes.
  - Implemented row-locked (`SELECT ... FOR UPDATE`) `QUEUED -> PROCESSING -> COMPLETED / FAILED` transitions, duplicate-execution guards, retryable vs. deterministic error classification with sanitized error messages, orphaned-chunk cleanup on failure/mid-flight deletion, and stale `PROCESSING` job recovery.
- **Tests & Checks Run**:
  - `docker compose up --build -d`: `veridoc-api`, `veridoc-worker`, `veridoc-postgres`, and `veridoc-redis` all healthy; `GET /health` returned `200` (`database=ok`, `redis=ok`).
  - Live Docker end-to-end smoke check: uploaded PDF -> `202 QUEUED` -> worker processed with `BAAI/bge-small-en-v1.5` -> `COMPLETED` (`attempts=1`, `page_count=1`, `chunk_count=1`) -> deleted cleanly (`total=0`).
  - `pytest`: 60 passed, 0 failed, 0 skipped (44 unit tests + 16 integration tests against live PostgreSQL `veridoc_test` and live Redis DB `15`).
  - `ruff check app tests migrations` and `ruff format --check app tests migrations`: passed.
- **Known Limitations / Notes**:
  - Worker cold-start on an empty `veridoc_hf_cache` volume downloads `BAAI/bge-small-en-v1.5` from Hugging Face Hub on the first ingested document (~100s on initial run; cached thereafter).
  - Hybrid retrieval (FTS + `pgvector` + RRF) and LLM generation remain scheduled for Milestones 6–7.

### Milestone 4 — Embeddings and Vector Storage
- **Status**: Completed (Pushed to `origin/main`)
- **Date**: 2026-12-02
- **Commit**: `41f99acf2eb8fd61ca66e2ad906cc6e72778f674` (`41f99ac`)
- **Summary**:
  - Added `sentence-transformers==5.1.2` and `torch==2.15.0` (CPU wheel in `.venv` and `Dockerfile`) to `pyproject.toml`.
  - Implemented `EmbeddingProvider`, `l2_normalize`, and lazy-loaded `SentenceTransformerEmbedder` (`app/ingestion/embeddings.py`) generating 384-dim L2-normalized vectors for `BAAI/bge-small-en-v1.5` with configurable BGE query instruction prefix and shape/norm validation.
  - Implemented `ChunkRepository` and `ChunkSearchResult` (`app/repositories/chunk_repository.py`) with atomic idempotent `replace_document_chunks` and `pgvector` cosine similarity querying (`search_similar` filtering `COMPLETED` documents and optional `document_ids`).
  - Added Alembic migration `0002_chunk_embedding_hnsw` creating `ix_document_chunks_embedding_hnsw` (`HNSW` with `vector_cosine_ops`, `m=16`, `ef_construction=64`) and updated `DocumentChunk` model metadata.
  - Added offline unit tests (`tests/unit/test_embeddings.py`) and live PostgreSQL/pgvector integration tests (`tests/integration/test_vector_storage.py`, updated `tests/integration/test_migrations.py`).
- **Tests & Checks Run**:
  - `alembic upgrade head` against Docker PostgreSQL (`localhost:5434/veridoc`): applied `0002_chunk_embedding_hnsw (head)`.
  - Live `BAAI/bge-small-en-v1.5` smoke check: `dim=384`, `norm_q=1.0`, `norm_d0=1.0`, paid-leave paraphrase similarity `0.7192` > unrelated passage `0.4745`.
  - `pytest`: 51 passed, 0 failed, 0 skipped (39 unit tests + 12 PostgreSQL/pgvector integration tests).
  - `ruff check app tests migrations` and `ruff format --check app tests migrations`: passed.
- **Known Limitations / Notes**:
  - Live `docker compose up --build` for the updated `Dockerfile` (`torch==2.15.0` CPU + `sentence-transformers==5.1.2`) was not rebuilt in Milestone 4; `docker compose config -q` validated the Compose file.
  - Redis/ARQ background ingestion connecting upload -> parse -> chunk -> embed -> persist is scheduled for Milestone 5.

### Milestone 3 — PDF Parsing and Chunking
- **Status**: Completed (Pushed to `origin/main`)
- **Date**: 2026-12-02
- **Commit**: `542ae88e5bb16ac5cd6782ec9769fb364119c26c` (`542ae88`)
- **Summary**:
  - Added `pymupdf==1.25.5` to `pyproject.toml` and installed into `.venv`.
  - Added configurable `CHUNK_SIZE_CHARS=1000` and `CHUNK_OVERLAP_CHARS=150` settings in `app/core/config.py` and `.env.example` (validating `chunk_overlap_chars < chunk_size_chars`), and documented defaults/limitations in `docs/DECISIONS.md` (`ADR-012`).
  - Implemented `PyMuPDFParser` and `normalize_extracted_text` (`app/ingestion/pdf_parser.py`) preserving 1-indexed `page_number` and handling missing (`PDF_FILE_NOT_FOUND`), corrupted (`CorruptedPDFError`), encrypted (`EncryptedPDFError`), and empty/zero-text (`EmptyPDFError`) PDFs safely.
  - Implemented `StructureAwareChunker` (`app/ingestion/chunker.py`) splitting per-page along paragraph, line, sentence, word, and fallback character boundaries with bounded word-aligned overlap, sequential `chunk_index`, `page_number`, `document_id`, and `token_count`.
- **Tests & Checks Run**:
  - `pytest`: 42 passed, 0 failed, 0 skipped (33 unit tests including 11 new parser/chunker tests + 9 PostgreSQL integration tests).
  - `ruff check app tests migrations` and `ruff format --check app tests migrations`: passed.
- **Known Limitations / Notes**:
  - Character-based chunk sizing approximates token limits; OCR for scanned image-only PDFs is out of initial scope (`EmptyPDFError`).
  - Embeddings (`BAAI/bge-small-en-v1.5`) and asynchronous ingestion are scheduled for Milestones 4 and 5.

### Milestone 2 — Database and Document Management
- **Status**: Completed (Pushed to `origin/main`)
- **Date**: 2026-12-02
- **Commit**: `8056c27eddd99dcaab3e0b9969eddfed0698c688` (`8056c27`)
- **Summary**:
  - Added `alembic==1.14.1`, `pgvector==0.3.6`, and `python-multipart==0.0.20` to `pyproject.toml` and installed into `.venv`.
  - Configured async Alembic (`alembic.ini`, `migrations/env.py`) and created initial migration `0001_initial_document_tables` enabling `vector` (`pgvector`) and creating `documents`, `document_chunks` (with `vector(384)` and `TSVECTOR` + `GIN` index), `ingestion_jobs`, check/FK cascade constraints, and `veridoc_set_updated_at()` `BEFORE UPDATE` triggers.
  - Implemented SQLAlchemy 2.x models (`app/db/models/`), Pydantic schemas (`app/schemas/document.py`, `app/schemas/ingestion.py`), `DocumentRepository` (`app/repositories/document_repository.py`), `DocumentService` (`app/services/document_service.py`), and `/api/v1/documents` endpoints (`upload`, `list`, `get`, `status`, `delete`).
  - Implemented strict PDF upload validation (`.pdf` extension, `application/pdf` MIME, `%PDF-` magic bytes, non-empty, configurable max size, SHA-256 deduplication, filename sanitization, and UUID storage with path-traversal protection) persisting `QUEUED` `documents` + `ingestion_jobs` rows without premature Redis/ARQ dispatch.
- **Tests & Checks Run**:
  - `alembic upgrade head` against Docker PostgreSQL (`localhost:5434/veridoc`): applied `0001_initial_document_tables (head)`.
  - `docker compose up --build -d`: `veridoc-api` and `veridoc-postgres` healthy; `GET /health` returned `200` (`database=ok`); `GET /api/v1/documents` returned `200` (`items=[]`, `total=0`).
  - `pytest`: 31 passed, 0 failed, 0 skipped (22 unit tests + 9 integration tests against live PostgreSQL `veridoc_test`, including Alembic downgrade/upgrade round-trip, upload validation, duplicate `409`, `updated_at` trigger, cascade delete, and `404` checks).
  - `ruff check app tests migrations` and `ruff format --check app tests migrations`: passed.
- **Known Limitations / Notes**:
  - Uploaded documents remain in `QUEUED` state until Milestone 3–5 implement PDF parsing, chunking, embeddings, and Redis/ARQ background ingestion.
  - `ix_document_chunks_embedding_hnsw` index is deferred to Milestone 4 per `ADR-011`.

### Milestone 1 — Project Foundation
- **Status**: Completed (Pushed to `origin/main`; live Docker verification passed)
- **Date**: 2026-12-02
- **Commit**: `5b0ec774fa2ca4e55a0e44c0ee1bf58b66c38770` (`5b0ec77`) and `9bdde24a0c5f5c73b8c020273e88c4ff487f05682` (`9bdde24`)
- **Summary**:
  - Resolved Milestone 0 review discrepancies in [API_SPECIFICATION.md](API_SPECIFICATION.md), [DATABASE_DESIGN.md](DATABASE_DESIGN.md), [DEVELOPMENT_ROADMAP.md](DEVELOPMENT_ROADMAP.md), and [DECISIONS.md](DECISIONS.md) (`ADR-011`).
  - Standardized on Python 3.12 (`requires-python = ">=3.12,<3.13"`), created an isolated `.venv` using Python 3.12.10, and pinned dependencies in `pyproject.toml`.
  - Implemented FastAPI app factory (`app/main.py`), Pydantic v2 settings (`app/core/config.py`), structured JSON/console logging (`app/core/logging.py`), standardized error handling (`app/core/exceptions.py`), async SQLAlchemy engine/health probe (`app/db/session.py`), and `GET /health`.
  - Added `Dockerfile` (`python:3.12-slim`), `docker-compose.yml` (`postgres` + `api`), `.env.example`, `.gitignore`, `.dockerignore`, and `docs/TESTING.md`.
  - Updated `docker-compose.yml`, `.env.example`, and `README.md` to make the PostgreSQL host port configurable (`${POSTGRES_PORT:-5434}:5432`, defaulting to `5434` to avoid host port `5432` conflicts) while keeping the internal API connection on `postgres:5432`.
- **Tests & Checks Run**:
  - `pytest`: 14 passed, 0 failed, 0 skipped (unit tests covering settings, logging, error handling, and `/health`).
  - `ruff check app tests` and `ruff format --check app tests`: passed.
  - `docker compose config -q`: passed (`docker-compose.yml` syntax and schema validated).
  - Live `docker compose up --build -d` verified by owner (`veridoc-postgres` and `veridoc-api` healthy; `GET /health` returned `status=ok`, `database=ok`).
- **Known Limitations / Notes**:
  - `GET /health` reports `redis: "not_configured"` until Milestone 5 introduces Redis and the ARQ worker.

### Milestone 0 — Repository Inspection and Architecture
- **Status**: Completed (Pushed to `origin/main`)
- **Date**: 2026-12-02
- **Commit**: `9fe73cbd0669f4a0a07a3e228827d88d6f487f05` (`9fe73cb`)
- **Summary**:
  - Inspected repository root (`C:\Users\Nisat Sama\VeriDoc`): newly initialized Git repository on `main` with `origin` configured and zero prior commits or source files.
  - Confirmed host environment (`Python 3.14.2` installed; Docker target will pin Python 3.12+ for reproducibility).
  - Finalized modular monolith architecture, database schema (`documents`, `document_chunks`, `ingestion_jobs`, `query_logs`, `evaluation_runs`), REST API contracts (`/api/v1`), engineering decisions (ADRs), and 12-milestone incremental roadmap.
  - Created initial governance and architecture documentation:
    - `AGENTS.md`
    - `README.md`
    - `docs/ARCHITECTURE.md`
    - `docs/DATABASE_DESIGN.md`
    - `docs/API_SPECIFICATION.md`
    - `docs/DEVELOPMENT_ROADMAP.md`
    - `docs/DECISIONS.md`
    - `docs/PROGRESS.md`
- **Tests Run**: Not applicable (documentation-only milestone).
- **Known Limitations / Notes**:
  - `docs/TESTING.md` and `docs/DEPLOYMENT.md` will be introduced in Milestone 1/11 and Milestone 12 respectively once test tooling and deployment configs exist, keeping documentation aligned with actual codebase state.
  - No application code, `.env`, Docker files, or migrations have been created yet (scheduled for Milestones 1–2).

---

## Remaining Milestones
- Milestone 12: Deployment and Final Documentation
