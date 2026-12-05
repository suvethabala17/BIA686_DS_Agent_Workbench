# CLAUDE.md — BIA686 DS Agent Workbench

Permanent rules for anyone (human or AI) working in this repo. These override convenience.

## Project

- Project name: **BIA686 DS Agent Workbench**. The Python package is **`dsagent`** (src layout: `src/dsagent/`).
- What it is: an open-source, multi-agent data science workbench. A user uploads a tabular dataset and states a
  goal. A principal (supervisor) agent coordinates five specialist agents (below).
- **Agents: Principal + 5 specialists.** Data Auditor (profiling + data quality/leakage merged), Feature Engineer,
  Model Builder (modeling + tuning diagnostics merged), Explainer (SHAP), Critic. There is **no separate
  Reporter**: the report is a template the Principal fills, and every number in it is a placeholder resolved from
  tool outputs.
- Phase 9 added a **Chat** front-end agent (it starts runs and answers from tool outputs; it is not a pipeline
  specialist) and a **clustering** path, where the Model Builder acts as Cluster Builder with its own allowlist.
- **Target finish date: 2026-11-24.** The official course deadline is about 2026-12-10. Scope is trimmed to fit;
  anything cut is listed under "Future roadmap (post-deadline)" in `docs/ARCHITECTURE.md`. It must still stay
  deployable later (API + UI split, config-driven, no hard-coded local paths or keys).
- Design reference: `docs/ARCHITECTURE.md`. Notes on the reference repo: `docs/REFERENCE_NOTES.md`.

## Non-negotiable rules

1. **Tools compute, agents decide.** LLMs never calculate statistics or metrics. Every number shown to the user
   must come from a deterministic Python tool's output. Agents may quote, compare, and interpret tool numbers, but
   never invent or re-derive them.
2. **Every tool** is a typed Python function with Pydantic input/output models, a docstring, and a pytest test.
   Tools must work with **no LLM present**, and they must be importable and testable on their own.
3. **The core engine** (`dsagent.core`, `dsagent.tools`) has **zero dependency** on the UI (Streamlit) or on any
   specific LLM provider. `ui/` and `dsagent.api` depend on the core, never the reverse.
4. **All LLM calls go through one adapter**, `dsagent.llm`, which uses LiteLLM. Provider and model come from
   `config/llm.yaml`, never hard-coded in agent code. No other module imports `litellm` or a provider SDK.
5. **LLM-generated code** may only run in a **separate-process sandbox**, never `exec()`/`eval()` in the main
   process. The subprocess sandbox isolates crashes; it is *not* a security boundary. **Docker isolation is required
   before any public deployment.**
6. **Held-out test split** is created once, at upload, and is **never** used during feature search, model
   selection, or tuning. Only the final evaluation step may read it, and only once per run.
7. **Agents never receive raw dataframes**, only compact summaries produced by tools (Pydantic models serialized to
   compact JSON). No sample rows in prompts.
8. **Open-source dependencies only** unless the project owner approves otherwise.
9. **No H2O.** The modeling stack is scikit-learn, LightGBM, XGBoost, and Optuna. (CatBoost and HistGB are
   post-deadline roadmap items, not in the trimmed scope.)
10. **Secrets:** never read, print, or log the contents of `.env`. The app may load it at runtime through
    `python-dotenv`. Code may check whether a key is *set*, but it must never log or echo a key value. `.env` is
    gitignored, and only `.env.example` (empty placeholders) is committed.
11. **`reference/`** holds a clone of `business-science/ai-data-science-team` for reading only. Never import from it.
    Never copy its architecture wholesale. If code is ever copied, keep its MIT notice and update
    `THIRD_PARTY_NOTICES.md`.

## Hardware budget (dev machine)

Intel i5-8265U, about 12 GB RAM, integrated graphics, **no GPU**. Defaults (in `config/limits.yaml`):

- Max about 100k rows per local run. Above that, take a stratified or random sample (seeded) and record a warning in
  RunState.
- Optuna: at most 50 trials per study (the trimmed Phase 1B tool caps itself at 30).
- `n_jobs=2` everywhere (sklearn, LightGBM, XGBoost, CatBoost `thread_count`, SHAP) so the laptop stays usable.
- CPU-only model params (no `device="cuda"`, no GPU tree methods).
- No Docker for now.

## LLM usage

- Profiles live in `config/llm.yaml`: `claude_dev` (default: every agent on Claude Haiku, needs
  `ANTHROPIC_API_KEY`), `claude` (demo / final evals: Principal and Critic on Sonnet, specialists on Haiku), `dev`
  (Groq), `backup` (Gemini AI Studio free tier) and `offline` (Ollama `qwen3:1.7b`). A profile can be chosen per
  agent or per run (`scripts/run_agents.py --profile ...`). Fallback order: `claude_dev -> dev -> backup`.
- The adapter does all of the following. Don't re-implement any of it elsewhere:
  - automatic fallback to the next profile, logged
  - LiteLLM response caching in development
  - an RPM/TPM rate-limit guard with retry and backoff
  - per-run token and request accounting
- Keep prompts small. Groq's free tier allows about 30 requests/min and only about 8k tokens/min.

## Environment (Windows, PowerShell)

The dev machine runs Windows, so give **PowerShell** commands (not bash).

```powershell
uv sync                      # create .venv and install deps from pyproject/uv.lock
uv run pytest                # run tests (fast ones; tests marked "slow" are excluded by default)
uv run pytest -m slow        # run only the slow tests
uv run ruff check .          # lint
uv run streamlit run ui/app.py           # UI (later phase)
uv run uvicorn dsagent.api.main:app --reload   # API (later phase)
```

## Conventions

- Python 3.12–3.13. Type hints everywhere. Pydantic v2 models for all tool I/O and for `RunState`.
- Use `logging` (logger names under `dsagent.*`), not `print`.
- Prefer polars or duckdb for heavy data work. Convert to pandas only at library boundaries (sklearn, SHAP).
- Charts are Plotly figure JSON produced by tools in `dsagent.tools.charts`.
- Random seeds come from config. Every tool that randomizes takes a `seed` input.
- Tests live in `tests/`, mirror the package layout, use no network, and use no real LLM (use a fake
  `completion_fn`).
