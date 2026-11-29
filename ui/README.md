# ui/

Streamlit front end. It imports `dsagent.service` only (enforced by a test); the core never imports from here.

    uv run streamlit run ui/app.py

Pages: Analysis (live run, then 8 result tabs), Past runs, Evaluation (scorecards side by side).
Runs are stored in `runs/` (override with `DSAGENT_RUNS_DIR`). The Anthropic key is read from `.env`.
