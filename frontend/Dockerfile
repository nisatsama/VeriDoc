FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    PYTHONPATH=/app \
    STREAMLIT_BROWSER_GATHER_USAGE_STATS=false

WORKDIR /app

RUN addgroup --system veridoc && adduser --system --ingroup veridoc veridoc

RUN pip install --upgrade pip \
    && pip install --no-cache-dir \
        streamlit==1.69.0 \
        pillow==13.0.0 \
        httpx==0.28.1 \
        pydantic==2.10.6 \
        pydantic-settings==2.8.1

COPY frontend ./frontend

USER veridoc

EXPOSE 8501

HEALTHCHECK --interval=30s --timeout=5s --start-period=15s --retries=3 \
    CMD ["python", "-c", "import os, urllib.request; port=os.environ.get('PORT','8501'); urllib.request.urlopen(f'http://127.0.0.1:{port}/_stcore/health', timeout=3)"]

CMD ["sh", "-c", "exec streamlit run frontend/app.py --server.port=${PORT:-8501} --server.address=0.0.0.0 --server.headless=true"]
