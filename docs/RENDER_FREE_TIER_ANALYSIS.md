# VeriDoc — $0/Month Render Free-Tier Feasibility & Cost Analysis

> **Bottom line (honest verdict):** `render.yaml` on branch `deploy/veridoc-render-free` is strictly **$0/month** (`plan: free` on every resource, zero persistent disks), **preserving** PostgreSQL, `pgvector`, `pg_trgm`, Redis, hybrid retrieval, RAG, authentication, and document processing. However, **running the full unmodified PyTorch + `sentence-transformers` + `BAAI/bge-small-en-v1.5` + FastAPI + ARQ worker stack inside Render's 512 MB Free Web Service WILL exceed the RAM limit and crash (OOM).**

---

## 1. Measured Memory Footprint (Python 3.12, `.venv`)

Actual process Working Set (RSS) measured directly in this repository's Python 3.12.10 environment (`torch==2.15.0+cpu`, `sentence-transformers==5.1.2`):

| Import / Layer | Measured RSS (MB) | Delta (MB) | Fits in 512 MB? |
|---|---:|---:|:---:|
| Base Python 3.12 interpreter | **15.0** | — | Yes |
| `+ fastapi, pydantic, sqlalchemy, asyncpg, redis, arq` | **69.3** | +54.3 | Yes |
| `+ pymupdf (fitz), python-docx, langdetect` | **96.5** | +27.2 | Yes |
| `+ torch` (CPU) | **259.8** | +163.3 | Yes |
| `+ sentence_transformers` | **431.0** | +171.2 | Tight |
| `+ import app.main` (before loading BGE weights!) | **558.0** | +127.0 | **NO (+46 MB over)** |

### Additional runtime memory NOT yet included above
- **`BAAI/bge-small-en-v1.5` weights** (~127.3 MB `model.safetensors` / `pytorch_model.bin`, plus tokenizer & PyTorch inference buffers): roughly **+200–350 MB** on first load.
- **Second Python process (`arq app.workers.worker.WorkerSettings`)**: importing `torch` + `sentence_transformers` + BGE weights **again** adds roughly **+750–1,000 MB** when co-run in the same container via `scripts/render_start.sh`.
- **PDF parsing + batch embedding (`batch_size=32`)**: spikes dynamically on multi-page uploads.

**Estimated realistic peak RAM:**
- API alone (with local BGE loaded): **~750–900 MB** (over 512 MB)
- API + ARQ worker co-running in one container: **~1.5–1.9 GB** (**~3×–3.7×** over 512 MB)

**Conclusion on Questions 7 & 8:**
- PyTorch + BGE + FastAPI **alone** cannot fit inside 512 MB RAM.
- The ARQ worker **cannot safely run alongside FastAPI** on a 512 MB Free instance.

---

## 2. Actual Render Free-Tier Limitations

| Component | Render Free Plan | Key Hard Limits | Impact on VeriDoc |
|---|---|---|---|
| **Web Service (`veridoc-api`)** | `plan: free` ($0) | **512 MB RAM**, ~0.1 CPU, spins down after **15 min idle** (~1 min cold start), **no persistent disk**, ephemeral FS, **750 hrs/mo** shared across workspace | **OOM with PyTorch/BGE + ARQ**; uploads & HF cache wiped on every restart/sleep |
| **Web Service (`veridoc-frontend`)** | `plan: free` ($0) | Same as above; shares the **750 hrs/mo** workspace quota | Streamlit **cannot** be a Static Site (needs Python + WebSockets); cold starts ~1 min |
| **PostgreSQL (`veridoc-db`)** | `plan: free` ($0) | **Expires after 30 days** (+14-day grace, then deleted), **1 GB storage**, no backups, 1 free DB/workspace | Supports `pgvector` & `pg_trgm` on PG 16, but **temporary (30-day lifespan)** |
| **Key Value (`veridoc-redis`)** | `plan: free` ($0) | **25 MB RAM**, max 50 connections, **in-memory only (no disk persistence)** | Works for ARQ/cache/rate limits in small demos, but restarts wipe queued jobs |
| **Persistent Disk** | Not allowed on free | Must be paid ($0.25/GB/month) | Removed from `render.yaml` |

---

## 3. Question-by-Question Engineering Answers

- **Can Streamlit be deployed as a Render Static Site?** **No.** `frontend/app.py` executes Python server-side and keeps a live WebSocket (`/_stcore/stream`) open to the browser. Free alternative: **Streamlit Community Cloud** ($0/month, no Render instance-hour consumption).
- **How can BGE model weights be cached without a persistent disk?**
  1. **Bake weights into the Docker image at build time** (`RUN python -c "from sentence_transformers import SentenceTransformer; SentenceTransformer('BAAI/bge-small-en-v1.5')"`) — removes cold-start Hugging Face downloads, adds ~130 MB to image size, does **not** reduce RAM.
  2. **Ephemeral `/tmp/veridoc_hf_cache` (current `render.yaml`)** — downloads ~127 MB from Hugging Face on each cold start after spin-down.
- **How to avoid breaking document storage without a persistent disk?**
  - Current `render.yaml` sets `STORAGE_DIR=/tmp/veridoc_storage` so uploads succeed **while the container stays awake**, and ingested text/chunks/vectors survive in PostgreSQL. **However, raw uploaded files in `/tmp/veridoc_storage` are wiped on every restart/15-min sleep**, so any re-processing/queued job during a restart fails.
  - Permanent $0 fix: add an S3-compatible storage adapter targeting **Cloudflare R2 Free** (10 GB storage, 0 egress fees).

---

## 4. Detailed Monthly Cost Breakdown

| Option | Backend + Worker | DB (`pgvector` + `pg_trgm`) | Redis | Frontend | Raw File Storage | Total / Month | Viable? |
|---|---|---|---|---|---|---:|---|
| **A. Previous `render.yaml`** (`deploy/veridoc-render`) | Render `standard` (2 GB) | Render PG `basic-256mb` | Render KV `starter` | Render `starter` | Render Disk 10 GB | Paid (check Render pricing page) | Yes |
| **B. Strict Render Free** (`deploy/veridoc-render-free`) | Render `free` (512 MB) | Render PG `free` (30d expiry) | Render KV `free` (25 MB) | Render `free` | Ephemeral `/tmp` | **$0.00** | **No — OOMs & DB expires in 30 days** |
| **C. Viable $0/mo External-Embedding Stack** | Render `free` (512 MB) — **~97 MB RSS** | **Neon Free** PG 16 (1 GB, no expiry) | Render KV `free` (25 MB) or **Upstash Free** (250 MB, 500k cmds/mo*) | **Streamlit Community Cloud** ($0) | **Cloudflare R2 Free** (10 GB) | **$0.00** | **Yes** — requires replacing local PyTorch/BGE with an API embedder (e.g. Gemini Embeddings) + R2 storage adapter |
| **D. Viable $0/mo Local-BGE Stack** | **HF Spaces Free** (Docker, 2 vCPU, **16 GB RAM**, 50 GB disk — check current account eligibility) | **Neon Free** PG 16 (1 GB, no expiry) | Render KV `free` or **Upstash Free** | **Streamlit Community Cloud** ($0) | **Cloudflare R2 Free** (10 GB) | **$0.00** | **Yes** — preserves local PyTorch + `BAAI/bge-small-en-v1.5` |

*\*Note on Upstash Free + ARQ: ARQ workers continuously poll Redis queues (`ZRANGEBYSCORE` / `BLPOP`), which can exhaust a 500k commands/month cap over a full month if left running 24/7. Tune `poll_delay` higher (e.g. `5–15s`) or use Render Key Value Free for low-traffic demos.*

---

## 5. Recommended Next Step (Requires Your Approval Before Code Changes)

To stay at **$0.00/month** without OOM crashes, 30-day database deletion, or lost uploads, choose **one** path:
1. **Keep local `BAAI/bge-small-en-v1.5` (Option D)**: Keep `Dockerfile` unchanged and host `api` + `worker` on a free container host with >= 2 GB RAM (e.g., Hugging Face Spaces CPU Basic 16 GB, subject to current free-tier eligibility) + **Neon Free** (`pgvector` + `pg_trgm`) + **Streamlit Community Cloud**.
2. **Switch embeddings to Gemini Embedding API (Option C)**: Drops backend RSS from **558 MB → ~97 MB** (`torch` & `sentence-transformers` become optional dependencies), allowing **Render Free (512 MB)** to run FastAPI cleanly alongside **Neon Free** + **Cloudflare R2 Free** + **Streamlit Community Cloud**. *(Note: requires re-embedding documents with the new embedding model/dimension).*
