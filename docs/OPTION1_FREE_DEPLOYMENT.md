# VeriDoc — Option 1 Deployment Guide ($0/Month, No Credit Card)

> **Status**: Implementation and offline tests are prepared on branch `deploy/veridoc-render-free`. **No live cloud services have been provisioned or verified from this environment.** Follow the provider steps below to go live.

## 1. Architecture Summary

| Component | Provider | Plan / Cost | Credit Card? | Key Limits |
|---|---|---:|:---:|---|
| **Backend + Ingestion** | Render Web Service (`Dockerfile.render`) | Free (**$0/mo**) | No | 512 MB RAM, sleeps after 15 min idle (~30–60s cold start), 750 hrs/mo |
| **PostgreSQL (`pgvector` + `pg_trgm`)** | Neon PostgreSQL 16 | Free (**$0/mo**) | No | 1 GB storage, 100 CU-hrs/mo, scales to zero, **no 30-day expiry** |
| **Redis (cache + rate limits)** | Upstash Redis | Free (**$0/mo**) | No | 250 MB RAM, 500k cmds/mo (zero idle ARQ polling in `in_process` mode) |
| **Raw File Storage** | Backblaze B2 (private S3 API) | Free (**$0/mo**) | No | 10 GB storage, egress free up to 3× avg storage |
| **Embeddings (384-dim)** | Google Gemini `gemini-embedding-001` | Free (**$0/mo**) | No | 100 RPM, 30k TPM, 1,000 RPD, `output_dimensionality=384` |
| **LLM Generation** | Google Gemini `gemini-2.5-flash` | Free (**$0/mo**) | No | Subject to Google AI Studio free-tier quota |
| **Frontend UI** | Streamlit Community Cloud | Free (**$0/mo**) | No | 690 MB–2.7 GB RAM, sleeps after 12h idle (click to wake), 1 private repo max |

**Total monthly cost: $0.00/month**

### Why This Fits Render Free (512 MB RAM)
- `Dockerfile.render` installs `.[s3]` **without** `torch` or `sentence-transformers` (kept in `.[local-ml]` for local dev and Docker Compose; `numpy` remains installed transitively because `pgvector==0.3.6` requires it).
- `INGESTION_EXECUTION_MODE=in_process` runs a bounded, single-concurrency (`1`) PostgreSQL-backed ingestion dispatcher inside FastAPI's event loop — **no second Python OS process** and **no untracked `asyncio.create_task()` calls**.
- On startup, `lifespan()` recovers stale `PROCESSING` jobs and resumes leftover `QUEUED` jobs from PostgreSQL, surviving Render 15-minute idle spin-downs and restarts.
- **Note on measured container RAM**: Docker Desktop is unavailable on this local Windows host, so **actual Render/Linux container cgroup RSS is verified via GitHub Actions `render-image-smoke` and the Render Metrics tab after deploy**. Local Python 3.12 import RSS of `app.main` without PyTorch/`sentence-transformers` was **304.0 MB**; confirm live peak memory in Render's **Metrics** tab after deploy!

---

## 2. Vector-Space Integrity Warning (Switching Between BGE and Gemini)

Both `BAAI/bge-small-en-v1.5` and `gemini-embedding-001` (`output_dimensionality=384`) use **384 dimensions**, so the PostgreSQL `Vector(384)` schema and HNSW index require **zero migrations**.

**HOWEVER, their vector spaces are incompatible.** Never mix BGE vectors and Gemini vectors in the same database table.
- VeriDoc now records `embedding_provider` and `embedding_model` in `documents.nlp_metadata` on every completed ingestion job.
- To check if existing documents were embedded by a different provider:
  ```sql
  SELECT id, filename, nlp_metadata->>'embedding_provider' AS provider,
         nlp_metadata->>'embedding_model' AS model
  FROM documents
  WHERE status = 'COMPLETED';
  ```
- When switching providers, delete and re-upload (or truncate `documents`/`document_chunks` and re-ingest) so every row matches the active `EMBEDDING_PROVIDER`.

---

## 3. Complete Environment Variable Reference (`veridoc-api` on Render)

| Variable | Value / Source | Required |
|---|---|---:|
| `APP_ENV` | `production` | Yes |
| `APP_DEBUG` | `false` | Yes |
| `LOG_FORMAT` | `json` | Yes |
| `DATABASE_URL` | Neon **pooled** connection string (`postgres://...` or `postgresql://...`; SSL & `asyncpg` normalized automatically) | Yes |
| `DATABASE_DIRECT_URL` | Neon **direct** (non-pooler) connection string (used by Alembic on startup) | Recommended |
| `DATABASE_SSL_REQUIRED` | `true` | Yes |
| `REDIS_URL` | Upstash TLS URL (`rediss://default:<password>@<host>:6379`) | Yes |
| `INGESTION_EXECUTION_MODE` | `in_process` | Yes |
| `INGESTION_IN_PROCESS_CONCURRENCY` | `1` | Yes |
| `STORAGE_BACKEND` | `s3` | Yes |
| `S3_ENDPOINT_URL` | Backblaze B2 S3 endpoint (e.g. `https://s3.us-west-004.backblazeb2.com`) | Yes |
| `S3_BUCKET_NAME` | Your private Backblaze B2 bucket name | Yes |
| `S3_ACCESS_KEY_ID` | Backblaze B2 Application Key ID (`keyID`) | Yes |
| `S3_SECRET_ACCESS_KEY` | Backblaze B2 Application Key (`applicationKey`) | Yes |
| `S3_REGION` | Region matching B2 endpoint (e.g. `us-west-004` for Backblaze B2; `auto` for R2) | Yes |
| `DB_POOL_SIZE` | `3` (lower memory footprint for 512 MB Render Free) | Optional |
| `DB_MAX_OVERFLOW` | `5` | Optional |
| `EMBEDDING_PROVIDER` | `gemini` | Yes |
| `GEMINI_EMBEDDING_MODEL` | `gemini-embedding-001` | Yes |
| `EMBEDDING_DIMENSION` | `384` | Yes |
| `LLM_PROVIDER` | `gemini` | Yes |
| `GEMINI_API_KEY` | Google AI Studio API key (`https://aistudio.google.com/apikey`) | Yes |
| `GEMINI_MODEL` | `gemini-2.5-flash` | Yes |
| `AUTH_ENABLED` | `true` | Yes |
| `AUTH_API_KEYS` | JSON dict `{"default":"<strong-random-32-byte-secret>"}` | Yes |
| `RATE_LIMIT_ENABLED` | `true` | Yes |
| `METRICS_ENABLED` | `true` | Yes |
| `METRICS_REQUIRE_AUTH` | `true` | Yes |
| `CORS_ORIGINS` | JSON array `["https://<your-app>.streamlit.app"]` | Yes |

---

## 4. Step-by-Step Setup Instructions

### A. Neon PostgreSQL Free
1. Sign up at https://neon.tech (no credit card) → **New Project** → PostgreSQL **16**.
2. Copy the **Pooled** connection string (`DATABASE_URL`) and the **Direct** connection string (`DATABASE_DIRECT_URL`).
3. Both `pgvector` and `pg_trgm` are enabled automatically when `alembic upgrade head` runs on startup.

### B. Upstash Redis Free
1. Sign up at https://upstash.com (no credit card) → **Create Database** (Free, region closest to Render Oregon).
2. Copy the **`rediss://...`** Redis connection URL (`REDIS_URL`).
3. Because `INGESTION_EXECUTION_MODE=in_process` does **not** run ARQ polling loops, Upstash only receives cache GET/SET and rate-limit INCR calls on real user requests.

### C. Backblaze B2 Free (No Credit Card)
1. Sign up at https://www.backblaze.com/cloud-storage (email/password, no credit card required for private S3 API usage).
2. Create a **Private** bucket (e.g., `veridoc-docs-<random>`).
3. Copy the bucket's **Endpoint** (`https://s3.<region>.backblazeb2.com`) → `S3_ENDPOINT_URL`.
4. Go to **App Keys** → **Add a New Application Key** scoped to that bucket (Read & Write) → copy `keyID` (`S3_ACCESS_KEY_ID`) and `applicationKey` (`S3_SECRET_ACCESS_KEY`).

### D. Google AI Studio (Gemini API Key)
1. Visit https://aistudio.google.com/apikey → create a free API key → `GEMINI_API_KEY`.

### E. Render Free Backend (`veridoc-api`)
1. Go to https://dashboard.render.com → **New +** → **Blueprint**.
2. Connect `nisatsama/VeriDoc`, select branch `deploy/veridoc-render-free` (or merge PR into `main` first).
3. Fill in all `sync: false` secrets from Section 3 (`CORS_ORIGINS` can temporarily be `["https://placeholder.streamlit.app"]` until Step F).
4. Click **Apply** and wait for `veridoc-api` to report **Live** on `/health/ready`.

### F. Streamlit Community Cloud Frontend
1. Go to https://share.streamlit.io → **New app** → connect `nisatsama/VeriDoc`.
2. Branch: `deploy/veridoc-render-free` (or `main` after merge).
3. Main file path: `frontend/app.py`.
4. In **Advanced settings → Secrets** (`secrets.toml`), add:
   ```toml
   BACKEND_BASE_URL = "https://<your-veridoc-api>.onrender.com"
   VERIDOC_API_KEY = "<exact-secret-matching-AUTH_API_KEYS>"
   API_V1_PREFIX = "/api/v1"
   MAX_UPLOAD_SIZE_MB = "20"
   REQUEST_TIMEOUT_SECONDS = "60.0"
   UPLOAD_TIMEOUT_SECONDS = "90.0"
   ```
   *(Note: Streamlit Community Cloud auto-installs `frontend/requirements.txt` if present; verify `frontend/requirements.txt` is selected or move/mirror if needed.)*
5. Deploy, copy your `https://<your-app>.streamlit.app` URL, set `CORS_ORIGINS='["https://<your-app>.streamlit.app"]'` in Render, and redeploy `veridoc-api`.

## 5. Post-Deployment Verification Checklist
```bash
curl -i https://<your-veridoc-api>.onrender.com/health/live
curl -i https://<your-veridoc-api>.onrender.com/health/ready
curl -i https://<your-veridoc-api>.onrender.com/api/v1/documents               # expect 401
curl -i -H "X-API-Key: <key>" https://<your-veridoc-api>.onrender.com/api/v1/documents
curl -i -H "X-API-Key: <key>" https://<your-veridoc-api>.onrender.com/metrics
```
Check Render **Metrics** tab for live RAM RSS (verify comfortably below 512 MB), then test PDF upload → wait for `COMPLETED` → ask a question with grounded citations on Streamlit Community Cloud.
