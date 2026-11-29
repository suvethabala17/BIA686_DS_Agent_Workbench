# BIA686 DS Agent Workbench

An open-source, multi-agent data science workbench. Upload a tabular dataset and state a goal. A principal agent
coordinates specialist agents for profiling, quality/leakage checks, feature engineering, modeling, tuning
diagnostics, SHAP explainability, critique, and reporting.

**Tools compute, agents decide.** Every number comes from a deterministic Python tool.

- Rules: [CLAUDE.md](CLAUDE.md)
- Design: [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md)
- Credits: [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md)

## Quick start (Windows PowerShell)

```powershell
uv sync
if (-not (Test-Path .env)) { Copy-Item .env.example .env }   # then paste your keys into .env
uv run pytest
```

Status: Phase 0 (scaffold + LLM adapter). Tools and agents come in later phases.
