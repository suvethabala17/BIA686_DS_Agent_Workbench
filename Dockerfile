# DS Agent Workbench: the API + web dashboard in one container.
#
#   docker compose up --build          # then open http://localhost:8000/
#
# No secrets are baked in: API keys come from .env, mounted read-only at runtime (see docker-compose.yml).
# Runs are written to /app/runs (a volume). CPU only, as on the dev laptop.
FROM python:3.13-slim

# LightGBM / XGBoost need the OpenMP runtime
RUN apt-get update && apt-get install -y --no-install-recommends libgomp1 curl \
    && rm -rf /var/lib/apt/lists/*
COPY --from=ghcr.io/astral-sh/uv:0.13 /uv /uvx /usr/local/bin/

WORKDIR /app
ENV UV_LINK_MODE=copy UV_COMPILE_BYTECODE=1 PYTHONUNBUFFERED=1 DSAGENT_RUNS_DIR=/app/runs

# dependencies first (cached layer), then the project
COPY pyproject.toml uv.lock README.md ./
RUN uv sync --frozen --no-dev --no-install-project
COPY src ./src
COPY config ./config
COPY playbooks ./playbooks
COPY ui ./ui
COPY scripts ./scripts
RUN uv sync --frozen --no-dev

RUN useradd --create-home --uid 1000 app && mkdir -p /app/runs /app/data && chown -R app:app /app/runs /app/data
USER app

EXPOSE 8000
HEALTHCHECK --interval=30s --timeout=5s --start-period=30s CMD curl -fs http://127.0.0.1:8000/api/health || exit 1
CMD ["uv", "run", "--no-dev", "uvicorn", "dsagent.api.app:app", "--host", "0.0.0.0", "--port", "8000"]
