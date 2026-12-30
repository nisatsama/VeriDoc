#!/bin/sh
set -eu

# Render mounts a single persistent disk per service; API and ARQ worker co-run here
# so uploaded files in STORAGE_DIR remain visible to the worker without S3/R2.
mkdir -p "${STORAGE_DIR:-/app/storage}" "${HF_HOME:-/app/.cache/huggingface}"

echo "Running Alembic database migrations..."
alembic upgrade head

echo "Starting ARQ background worker..."
arq app.workers.worker.WorkerSettings &
WORKER_PID=$!

echo "Starting FastAPI server on port ${PORT:-10000}..."
uvicorn app.main:app --host 0.0.0.0 --port "${PORT:-10000}" &
API_PID=$!

cleanup() {
    echo "Shutting down VeriDoc processes..."
    kill -TERM "$API_PID" "$WORKER_PID" 2>/dev/null || true
    wait "$API_PID" 2>/dev/null || true
    wait "$WORKER_PID" 2>/dev/null || true
}
trap cleanup TERM INT

while kill -0 "$API_PID" 2>/dev/null && kill -0 "$WORKER_PID" 2>/dev/null; do
    sleep 2
done

STATUS=0
if ! kill -0 "$API_PID" 2>/dev/null; then
    echo "API process exited unexpectedly." >&2
    STATUS=1
fi
if ! kill -0 "$WORKER_PID" 2>/dev/null; then
    echo "ARQ worker process exited unexpectedly." >&2
    STATUS=1
fi

cleanup
exit "$STATUS"
