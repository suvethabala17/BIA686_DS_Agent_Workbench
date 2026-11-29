#!/usr/bin/env bash
# One command to run the DS Agent Workbench on macOS / Linux: sync the venv, check .env, start the dashboard,
# open the browser.
#
#   ./scripts/start.sh            # http://127.0.0.1:8000/
#   PORT=8010 NO_BROWSER=1 ./scripts/start.sh
#
# Stop the server with Ctrl+C.
set -euo pipefail
cd "$(dirname "$0")/.."
PORT="${PORT:-8000}"
URL="http://127.0.0.1:${PORT}/"
step() { printf '\033[36m==> %s\033[0m\n' "$*"; }

# ---- 1. uv ----
step "Looking for uv"
if ! command -v uv >/dev/null 2>&1; then
  echo "uv was not found. Installing it for this user from https://astral.sh/uv (official installer)..."
  curl -LsSf https://astral.sh/uv/install.sh | sh
  export PATH="$HOME/.local/bin:$PATH"
fi

# ---- 2. the virtual environment ----
step "Syncing the virtual environment (uv sync)"
uv sync --frozen

# ---- 3. .env (API keys; values are never printed) ----
step "Checking .env"
if [ ! -f .env ]; then
  cp .env.example .env
  echo "Created .env from .env.example. Add at least one API key (ANTHROPIC_API_KEY for the default claude_dev"
  echo "profile; GROQ_API_KEY or GEMINI_API_KEY for the free tiers), then run this script again."
fi
if ! uv run python scripts/check_llm_keys.py --keys-only; then
  echo "The dashboard will start, but agent runs need a key. You can still browse past runs and evals."
fi

# ---- 4. the dashboard, then the browser ----
step "Starting the dashboard on ${URL} (Ctrl+C to stop)"
if [ -z "${NO_BROWSER:-}" ]; then
  (
    for _ in $(seq 1 90); do
      if curl -fs "${URL}api/health" >/dev/null 2>&1; then
        if command -v open >/dev/null 2>&1; then open "$URL"; elif command -v xdg-open >/dev/null 2>&1; then xdg-open "$URL"; fi
        exit 0
      fi
      sleep 1
    done
  ) &
fi
exec uv run uvicorn dsagent.api.app:app --host 127.0.0.1 --port "$PORT"
