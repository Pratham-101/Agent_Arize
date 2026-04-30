#!/usr/bin/env bash
# Run backend + frontend from repo root. Requires backend/.env with OPENAI_API_KEY.
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"

if [[ -s "${HOME}/.nvm/nvm.sh" ]]; then
  # shellcheck source=/dev/null
  source "${HOME}/.nvm/nvm.sh"
fi
export PATH="/usr/local/bin:/opt/homebrew/bin:${PATH}"

if [[ ! -f "$ROOT/backend/.env" ]]; then
  echo "Missing $ROOT/backend/.env — copy backend/.env.example and set OPENAI_API_KEY (and optional Arize vars)."
  exit 1
fi

set -a
# shellcheck source=/dev/null
source "$ROOT/backend/.env"
set +a

if [[ -z "${OPENAI_API_KEY:-}" ]]; then
  echo "OPENAI_API_KEY is empty in backend/.env"
  exit 1
fi

cleanup() {
  kill "${UVICORN_PID:-}" "${VITE_PID:-}" 2>/dev/null || true
}
trap cleanup EXIT INT TERM

cd "$ROOT/backend"
# shellcheck source=/dev/null
source .venv/bin/activate
uvicorn main:app --host 127.0.0.1 --port 8000 &
UVICORN_PID=$!

cd "$ROOT/frontend"
if ! command -v npm >/dev/null 2>&1; then
  echo "npm not found on PATH."
  exit 1
fi
npm run dev -- --host 127.0.0.1 --port 5173 &
VITE_PID=$!

echo "Backend http://127.0.0.1:8000  |  Frontend http://127.0.0.1:5173"
echo "Press Ctrl+C to stop both."
wait
