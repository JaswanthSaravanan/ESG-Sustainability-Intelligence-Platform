#!/usr/bin/env bash
set -euo pipefail

# Start FastAPI backend internally on port 8000
uvicorn backend.main:app --host 0.0.0.0 --port 8000 &
BACKEND_PID=$!

# Wait briefly for FastAPI health check
for i in $(seq 1 20); do
  if curl -fsS http://127.0.0.1:8000/health >/dev/null 2>&1; then
    break
  fi
  sleep 0.5
done

# Start Streamlit UI on platform-assigned $PORT (Render/Railway) or 8501 locally
UI_PORT="${PORT:-8501}"
exec streamlit run frontend/app.py \
  --server.port "${UI_PORT}" \
  --server.address 0.0.0.0 \
  --server.headless true \
  --browser.gatherUsageStats false
