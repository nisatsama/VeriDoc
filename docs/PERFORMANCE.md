# Performance, Caching & Scalability — VeriDoc

## 1. Caching Strategy & Safety Guarantees

1. **Redis JSON cache backend (`app/core/cache.py`)**:
   - Fail-open on transient `RedisError`/`OSError`/`TimeoutError` so Redis outages degrade cleanly to normal DB/compute without breaking API calls.
   - SHA-256 cache keys scoped by `prefix` + `namespace` + monotonic `corpus_version` counter (`veridoc:corpus_version:<namespace>`).
   - **O(1) invalidation**: `DocumentService.delete_document()` and `IngestionService.process_job()` (on `COMPLETED`) atomically increment `corpus_version` via `INCR` — zero blocking `KEYS *` / `SCAN` sweeps.
   - **Multi-tenant readiness**: `namespace` is built into every cache key and version counter so Phase 6 ownership/tenant isolation drops in cleanly without redesigning cache keys.
2. **Query embedding cache (`CachedQueryEmbedder` in `app/ingestion/embeddings.py`)**:
   - Bounded in-process LRU+TTL cache (`max_entries=256`, `EMBEDDING_CACHE_TTL_SECONDS=3600`) keyed by `(model_name, dimension, normalized_query)`.
   - Batch `embed_documents()` passes straight through uncached.
3. **Retrieval result cache (`RetrievalCache` in `app/retrieval/cache.py`)**:
   - Caches `RetrievalResult` payloads keyed by `(corpus_version, normalized_query, sorted(document_ids), mode, top_k, candidate_k, rrf_k, want_rerank, normalized_filters)`.
   - Never caches error responses or scope-validation failures.
   - Controlled globally via `CACHE_ENABLED=true` and `RETRIEVAL_CACHE_TTL_SECONDS=300`.

## 2. Database & Vector Index Tuning

- **Connection pool lifecycle**: added `DB_POOL_RECYCLE_SECONDS=1800` (`pool_recycle`) alongside existing `pool_size`, `max_overflow`, and `pool_pre_ping=True` in `app/db/session.py`.
- **`pgvector` HNSW tuning**: added `PGVECTOR_EF_SEARCH=40` (`1..1000`); when overridden from default `40`, `ChunkRepository.search_similar()` executes `SET LOCAL hnsw.ef_search = <int>` scoped strictly to the active transaction.
- **Indexes in place**:
  - `ix_document_chunks_embedding_hnsw` (`HNSW`, `m=16`, `ef_construction=64`, `vector_cosine_ops`) — migration `0002`
  - `ix_document_chunks_search_vector` (`GIN`, `tsvector`) — migration `0001`
  - `ix_document_chunks_content_trgm` (`GIN`, `gin_trgm_ops`) — migration `0006`
  - `ix_query_logs_conversation_created_at` — migration `0007`

## 3. Measured Local Cache Micro-Benchmark

> **Scope notice**: Measured locally with an in-process `InMemoryTTLCache` and simulated backend sleep latencies (10 ms embedder; 15 ms lexical + 15 ms vector). Real network Redis round-trips and live PostgreSQL `EXPLAIN ANALYZE` plans require a running Docker Compose stack and were **not** executed locally.

| Scenario | Uncached (Miss) | Cached Mean (Hit) | Cached p95 | Invalidated Properly |
|---|---|---|---|---|
| `CachedQueryEmbedder` (100 repeated queries, normalized whitespace) | `10.396 ms` | `0.0035 ms` | — | Yes (`hits=100, misses=1`) |
| `RetrievalCache` (50 repeated queries + version bump) | `42.440 ms` | `0.033 ms` | `0.056 ms` | Yes (`after_invalidation_hit=False`, `backend_calls=2`) |

## 4. Next Benchmarks (Pending Live Docker / PostgreSQL)

- Run `EXPLAIN (ANALYZE, BUFFERS)` on `PostgresLexicalSearcher` (`search_vector` GIN + `content` `pg_trgm` GIN) and `ChunkRepository.search_similar()` (`hnsw.ef_search` sweep: `40`, `80`, `160`).
- Measure live Redis `GET`/`SET`/`INCR` latency overhead vs. PostgreSQL retrieval latency.
