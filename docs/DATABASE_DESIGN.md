# Database Design — VeriDoc

## 1. Engine & Extensions

- **RDBMS**: PostgreSQL 16
- **Extensions**:
  - `vector` (`pgvector`) for dense embedding storage and cosine similarity search.
  - Built-in PostgreSQL Full-Text Search (`tsvector` + `GIN` index) for lexical retrieval.
- **ORM & Migrations**: SQLAlchemy 2.x (`AsyncSession` via `asyncpg` at runtime) + Alembic (`migrations/`).

---

## 2. Entity-Relationship Overview

```mermaid
erDiagram
    DOCUMENTS ||--o{ DOCUMENT_CHUNKS : "has many (CASCADE)"
    DOCUMENTS ||--o{ INGESTION_JOBS : "tracks (CASCADE)"
    DOCUMENTS {
        uuid id PK
        varchar filename
        char_64 checksum UK
        varchar storage_path
        bigint file_size
        varchar content_type
        varchar status
        integer page_count
        timestamptz created_at
        timestamptz updated_at
    }
    DOCUMENT_CHUNKS {
        uuid id PK
        uuid document_id FK
        text content
        integer page_number
        integer chunk_index
        integer token_count
        vector_384 embedding
        tsvector search_vector
        timestamptz created_at
    }
    INGESTION_JOBS {
        uuid id PK
        uuid document_id FK
        varchar status
        integer attempts
        text error_message
        timestamptz started_at
        timestamptz completed_at
        timestamptz created_at
        timestamptz updated_at
    }
    QUERY_LOGS {
        uuid id PK
        text question
        jsonb document_ids
        jsonb retrieved_chunk_ids
        text answer
        boolean abstained
        jsonb citations
        integer invalid_citation_count
        integer latency_ms
        jsonb token_usage
        timestamptz created_at
    }
    EVALUATION_RUNS {
        uuid id PK
        varchar dataset_name
        jsonb config
        jsonb metrics
        jsonb sample_results
        varchar status
        timestamptz created_at
    }
```

---

## 3. Table Specifications

### 3.1 `documents`
Stores metadata and lifecycle state for each uploaded PDF.

| Column | Type | Constraints | Notes |
|---|---|---|---|
| `id` | `UUID` | `PRIMARY KEY` | Application-generated UUIDv4 |
| `filename` | `VARCHAR(255)` | `NOT NULL` | Sanitized original filename (display only) |
| `checksum` | `CHAR(64)` | `NOT NULL, UNIQUE` | Lowercase SHA-256 hex digest for deduplication |
| `storage_path` | `VARCHAR(512)` | `NOT NULL, UNIQUE` | Safe relative key inside storage root (e.g., `<uuid>.pdf`) |
| `file_size` | `BIGINT` | `NOT NULL, CHECK (file_size > 0)` | File size in bytes |
| `content_type` | `VARCHAR(100)` | `NOT NULL` | Validated MIME type (`application/pdf`) |
| `status` | `VARCHAR(20)` | `NOT NULL, CHECK (status IN ('QUEUED','PROCESSING','COMPLETED','FAILED'))` | Current document state |
| `page_count` | `INTEGER` | `NULL, CHECK (page_count >= 0)` | Populated upon PDF parsing |
| `created_at` | `TIMESTAMPTZ` | `NOT NULL, DEFAULT now()` | UTC creation timestamp |
| `updated_at` | `TIMESTAMPTZ` | `NOT NULL, DEFAULT now()` | UTC last update timestamp (`server_default=func.now()`, SQLAlchemy `onupdate=func.now()`) |

**Indexes**:
- `ux_documents_checksum` (Unique on `checksum`)
- `ix_documents_status_created_at` (`status`, `created_at DESC`)

---

### 3.2 `document_chunks`
Stores extracted passages, page provenance, embeddings, and full-text search vectors.

| Column | Type | Constraints | Notes |
|---|---|---|---|
| `id` | `UUID` | `PRIMARY KEY` | Stable chunk UUID cited by LLM |
| `document_id` | `UUID` | `NOT NULL, FK -> documents(id) ON DELETE CASCADE` | Owning document |
| `content` | `TEXT` | `NOT NULL` | Normalized chunk text |
| `page_number` | `INTEGER` | `NOT NULL, CHECK (page_number >= 1)` | 1-indexed PDF page number |
| `chunk_index` | `INTEGER` | `NOT NULL, CHECK (chunk_index >= 0)` | Sequential index within document |
| `token_count` | `INTEGER` | `NULL, CHECK (token_count >= 0)` | Approximate token count for diagnostics |
| `embedding` | `vector(384)` | `NOT NULL` | `BAAI/bge-small-en-v1.5` embedding (384 dims) |
| `search_vector` | `TSVECTOR` | `GENERATED ALWAYS AS (to_tsvector('english', coalesce(content, ''))) STORED` | Maintained automatically by PostgreSQL |
| `created_at` | `TIMESTAMPTZ` | `NOT NULL, DEFAULT now()` | UTC creation timestamp |

**Constraints & Indexes**:
- `uq_document_chunks_doc_idx`: `UNIQUE (document_id, chunk_index)`
- `ix_document_chunks_doc_page`: `(document_id, page_number)`
- `ix_document_chunks_search_vector`: `GIN (search_vector)`
- `ix_document_chunks_embedding_hnsw`: `HNSW (embedding vector_cosine_ops)` (added in Milestone 4 migration after `document_chunks` and `BAAI/bge-small-en-v1.5` embedding generation are established)

---

### 3.3 `ingestion_jobs`
Tracks asynchronous background ingestion attempts and failures.

| Column | Type | Constraints | Notes |
|---|---|---|---|
| `id` | `UUID` | `PRIMARY KEY` | Job UUID |
| `document_id` | `UUID` | `NOT NULL, FK -> documents(id) ON DELETE CASCADE` | Target document |
| `status` | `VARCHAR(20)` | `NOT NULL, CHECK (status IN ('QUEUED','PROCESSING','COMPLETED','FAILED'))` | Job state |
| `attempts` | `INTEGER` | `NOT NULL, DEFAULT 0, CHECK (attempts >= 0)` | Retry counter |
| `error_message` | `TEXT` | `NULL` | Sanitized error summary (never secrets/raw paths) |
| `started_at` | `TIMESTAMPTZ` | `NULL` | Timestamp when worker began |
| `completed_at` | `TIMESTAMPTZ` | `NULL` | Timestamp when job finished/failed |
| `created_at` | `TIMESTAMPTZ` | `NOT NULL, DEFAULT now()` | UTC creation timestamp |
| `updated_at` | `TIMESTAMPTZ` | `NOT NULL, DEFAULT now()` | UTC update timestamp (`server_default=func.now()`, SQLAlchemy `onupdate=func.now()`) |

**Indexes**:
- `ix_ingestion_jobs_document_created`: `(document_id, created_at DESC)`
- `ix_ingestion_jobs_status`: `(status)`

---

### 3.4 `query_logs`
Records operational telemetry for Q&A requests without duplicating full chunk bodies.

| Column | Type | Constraints | Notes |
|---|---|---|---|
| `id` | `UUID` | `PRIMARY KEY` | Query log UUID |
| `request_id` | `VARCHAR(64)` | `NOT NULL` | Request correlation identifier |
| `question` | `TEXT` | `NOT NULL` | User query string |
| `document_ids` | `JSONB` | `NOT NULL, DEFAULT '[]'` | Scoped document UUIDs (empty = all completed docs) |
| `retrieved_chunk_ids` | `JSONB` | `NOT NULL, DEFAULT '[]'` | Ordered list of retrieved chunk UUIDs |
| `answer` | `TEXT` | `NOT NULL, DEFAULT ''` | Generated answer or empty on upstream failure |
| `abstained` | `BOOLEAN` | `NOT NULL, DEFAULT false` | Whether system marked insufficient evidence / abstained |
| `citations` | `JSONB` | `NOT NULL, DEFAULT '[]'` | Evidence references (M7) / verified citations (M8) |
| `invalid_citation_count` | `INTEGER` | `NOT NULL, DEFAULT 0` | Count of citations rejected by verification (M8) |
| `provider` | `VARCHAR(50)` | `NOT NULL` | LLM provider identifier (`gemini`, `mock`) |
| `model` | `VARCHAR(100)` | `NOT NULL` | Configured model identifier |
| `status` | `VARCHAR(32)` | `NOT NULL, DEFAULT 'SUCCEEDED'` | `SUCCEEDED`, `INSUFFICIENT_EVIDENCE`, or `FAILED` |
| `error_code` | `VARCHAR(64)` | `NULL` | Machine-readable error code when `status='FAILED'` |
| `latency_ms` | `INTEGER` | `NOT NULL, CHECK (latency_ms >= 0)` | End-to-end query latency in ms |
| `token_usage` | `JSONB` | `NULL` | `{prompt_tokens, completion_tokens, total_tokens, model}` |
| `created_at` | `TIMESTAMPTZ` | `NOT NULL, DEFAULT now()` | UTC creation timestamp |

**Indexes**:
- `ix_query_logs_created_at`: `(created_at DESC)`
- `ix_query_logs_request_id`: `(request_id)`

---

### 3.5 `evaluation_runs`
Stores crash-safe, self-contained evaluation benchmark runs executed via `python -m app.evaluation.cli`.

| Column | Type | Constraints | Notes |
|---|---|---|---|
| `id` | `UUID` | `PRIMARY KEY` | Evaluation run UUID |
| `dataset_version` | `VARCHAR(32)` | `NOT NULL` | Version identifier (e.g. `v1`) |
| `status` | `VARCHAR(24)` | `NOT NULL, DEFAULT 'RUNNING', CHECK (status IN ('RUNNING','COMPLETED','FAILED'))` | Crash-safe lifecycle state |
| `heartbeat_at` | `TIMESTAMPTZ` | `NOT NULL, DEFAULT now()` | Periodic active-run heartbeat timestamp |
| `fixture_document_ids` | `JSONB` | `NOT NULL, DEFAULT '[]'::jsonb` | Pre-registered UUIDs of fixture docs owned by this run |
| `eval_query_log_ids` | `JSONB` | `NOT NULL, DEFAULT '[]'::jsonb` | Pre-registered UUIDs of `query_logs` owned by this run |
| `config` | `JSONB` | `NOT NULL, DEFAULT '{}'::jsonb` | Dataset SHA-256, provider/model, top_k, and runtime snapshot |
| `metrics` | `JSONB` | `NOT NULL, DEFAULT '{}'::jsonb` | Computed aggregate IR, citation, abstention, fact recall, and telemetry metrics |
| `sample_results` | `JSONB` | `NOT NULL, DEFAULT '[]'::jsonb` | Incrementally committed self-contained per-case diagnostic records |
| `failure_summary` | `TEXT` | `NULL` | Error summary on aborted or stale-reconciled runs |
| `created_at` | `TIMESTAMPTZ` | `NOT NULL, DEFAULT now()` | UTC creation timestamp |
| `completed_at` | `TIMESTAMPTZ` | `NULL` | UTC completion or stale-failure timestamp |

**Indexes**:
- `ix_evaluation_runs_created_at_desc`: `(created_at DESC)`
- `ix_evaluation_runs_status_heartbeat_at`: `(status, heartbeat_at)`
- `ix_evaluation_runs_dataset_version`: `(dataset_version)`

---

## 4. Transaction Boundaries, Idempotency & Deletion Rules

1. **Upload & Staged Enqueue**:
   - File is written to a temporary/UUID path under storage root, SHA-256 computed, and duplicate checksum checked.
   - `documents` (`QUEUED`) and `ingestion_jobs` (`QUEUED`) are committed in a single DB transaction.
   - **Milestone 2 vs. Milestone 5 staging**: In Milestone 2, upload persists `documents` and `ingestion_jobs` in `QUEUED` state without background execution. Starting in Milestone 5, Redis/ARQ dispatch runs immediately after the DB commit; if Redis enqueue fails, the DB records are marked `FAILED` (or rolled back with file cleanup) so no orphaned `QUEUED` record hangs forever.
2. **Idempotent Worker Retries**:
   - Before persisting chunks, the worker deletes any pre-existing `document_chunks` for `document_id` inside the same transaction that inserts the new chunks and updates `documents.status = 'COMPLETED'`.
   - If a job is already `COMPLETED`, duplicate task delivery exits early as a no-op.
3. **Safe Document Deletion (`DELETE /api/v1/documents/{document_id}`)**:
   - Inside a DB transaction, delete the `documents` row (`ON DELETE CASCADE` removes all `document_chunks` and `ingestion_jobs`).
   - Only after the DB commit succeeds, delete the physical PDF from `storage_path`. If file removal fails or the file is already absent, log a structured warning without restoring stale DB state (preventing broken pointers in live queries).
