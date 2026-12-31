FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    HF_HOME=/app/.cache/huggingface

WORKDIR /app

RUN addgroup --system veridoc && adduser --system --ingroup veridoc veridoc

COPY pyproject.toml README.md ./
COPY alembic.ini ./
COPY migrations ./migrations
COPY app ./app
COPY evals ./evals
COPY scripts ./scripts

RUN pip install --upgrade pip \
    && pip install --index-url https://download.pytorch.org/whl/cpu torch==2.15.0 \
    && pip install ".[local-ml]" \
    && mkdir -p /app/storage /app/.cache/huggingface /app/data \
    && chown -R veridoc:veridoc /app/storage /app/.cache /app/data \
    && chmod +x /app/scripts/render_start.sh

USER veridoc

EXPOSE 8000

HEALTHCHECK --interval=30s --timeout=5s --start-period=10s --retries=3 \
    CMD ["python", "-c", "import os, urllib.request; port=os.environ.get('PORT','8000'); urllib.request.urlopen(f'http://127.0.0.1:{port}/health/live', timeout=3)"]

CMD ["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8000"]
