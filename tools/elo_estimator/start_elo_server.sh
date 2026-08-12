#!/usr/bin/env bash
set -euo pipefail
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
APP="$(cd "$SCRIPT_DIR/../.." && pwd)"
PY="${BOARDROOM_PYTHON:-$APP/training/.venv/bin/python}"
PORT="${BOARDROOM_ELO_PORT:-18765}"
DEVICE="${BOARDROOM_ELO_DEVICE:-${ELO_DEVICE:-cuda}}"

export BOARDROOM_ROOT="$APP"
export BOARDROOM_ELO_PORT="$PORT"
export BOARDROOM_ELO_DEVICE="$DEVICE"
export ELO_DEVICE="$DEVICE"
export PYTHONPATH="$APP/tools/elo_estimator/src${PYTHONPATH:+:$PYTHONPATH}"
export PYTHONWARNINGS=ignore

if [[ ! -x "$PY" ]]; then
  PY=python3
fi

cd "$APP"
exec "$PY" "$SCRIPT_DIR/elo_server.py"
