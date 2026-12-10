#!/usr/bin/env bash
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
PYTHON="${EVERGREEN_PYTHON:-python3}"
"$PYTHON" -c 'import sys; assert (3,11) <= sys.version_info[:2] <= (3,12), "Use Python 3.11 or 3.12 (set EVERGREEN_PYTHON to its executable)."'
git -C "$ROOT" lfs version >/dev/null
git -C "$ROOT" lfs install --local
git -C "$ROOT" lfs pull
if [ ! -x "$ROOT/.venv/bin/python" ]; then
  "$PYTHON" -m venv "$ROOT/.venv"
fi
VENV_PYTHON="$ROOT/.venv/bin/python"
"$VENV_PYTHON" -m pip install --upgrade pip
if [ "$(uname -s)" = "Linux" ]; then
  "$VENV_PYTHON" -m pip install torch==2.9.1 torchvision==0.24.1 --index-url https://download.pytorch.org/whl/cpu
fi
"$VENV_PYTHON" -m pip install -r "$ROOT/requirements.txt"
"$VENV_PYTHON" -m pip check
"$VENV_PYTHON" "$ROOT/scripts/verify.py"
"$VENV_PYTHON" "$ROOT/scripts/import_kiosk.py"
echo "Setup complete. Run ./run_kiosk.sh or ./run_pipeline.sh from the repository."
