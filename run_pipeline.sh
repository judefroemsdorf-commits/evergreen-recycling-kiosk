#!/usr/bin/env bash
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PYTHON="$ROOT/.venv/bin/python"
if [ ! -x "$PYTHON" ]; then
  echo "Run bash $ROOT/scripts/setup.sh first."
  exit 1
fi
cd "$ROOT/yolo_pipeline"
exec "$PYTHON" -m streamlit run "$ROOT/yolo_pipeline/app.py" \
  --server.address 127.0.0.1 --server.headless true \
  --server.port "${EVERGREEN_PIPELINE_PORT:-8502}" \
  --browser.gatherUsageStats false "$@"
