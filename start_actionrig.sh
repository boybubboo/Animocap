#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$ROOT_DIR"

echo "================================================================"
echo "  ActionRig Studio — One-Click Local Launcher"
echo "================================================================"

if ! command -v node >/dev/null 2>&1; then
  echo "[ERROR] Node.js not found. Install LTS from https://nodejs.org/"
  exit 1
fi

PY_CMD=""
if command -v python3 >/dev/null 2>&1; then
  PY_CMD="python3"
elif command -v python >/dev/null 2>&1; then
  PY_CMD="python"
else
  echo "[ERROR] Python 3.10+ not found. Install from https://www.python.org/downloads/"
  exit 1
fi

if [ ! -x "node_modules/.bin/vite" ]; then
  echo "[1/3] First-time setup: running npm install..."
  npm install || npm install --legacy-peer-deps
else
  echo "[1/3] Web app packages already installed."
fi

cleanup() {
  echo ""
  echo "Stopping ActionRig Studio processes..."
  [ -n "${BRIDGE_PID:-}" ] && kill "$BRIDGE_PID" 2>/dev/null || true
  [ -n "${WEB_PID:-}" ] && kill "$WEB_PID" 2>/dev/null || true
}
trap cleanup EXIT INT TERM

echo "[2/3] Starting local dual-engine Python bridge on http://127.0.0.1:8765 ..."
"$PY_CMD" local_bridge/actionrig_dual_bridge.py &
BRIDGE_PID=$!

echo "[3/3] Starting ActionRig Studio web app on http://localhost:3173 ..."
./node_modules/.bin/vite --port 3173 --strictPort --host 127.0.0.1 &
WEB_PID=$!

sleep 4
if command -v open >/dev/null 2>&1; then
  open "http://localhost:3173"
elif command -v xdg-open >/dev/null 2>&1; then
  xdg-open "http://localhost:3173" >/dev/null 2>&1 || true
fi

echo "ActionRig Studio running at http://localhost:3173 (Ctrl+C to stop both)."
wait "$WEB_PID"
