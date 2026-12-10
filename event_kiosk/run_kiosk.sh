#!/usr/bin/env bash
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
PYTHON="$ROOT/.venv/bin/python"
if [ ! -x "$PYTHON" ]; then
  echo "Run bash $ROOT/scripts/setup.sh first."
  exit 1
fi
cd "$ROOT/event_kiosk"
echo "EverGreen kiosk: http://localhost:${EVERGREEN_KIOSK_PORT:-8501}"
while true; do
  set +e
  "$PYTHON" -m streamlit run "$ROOT/event_kiosk/event_kiosk.py" \
    --server.address 127.0.0.1 --server.headless true \
    --server.port "${EVERGREEN_KIOSK_PORT:-8501}" \
    --browser.gatherUsageStats false --theme.base dark \
    --theme.primaryColor '#34d399' "$@"
  code=$?
  set -e
  if [ "$code" -ne 42 ]; then exit "$code"; fi
  echo "Restarting kiosk to refresh cameras..."
  sleep 1
done
