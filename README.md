# BIA686 DS Agent Workbench

Upload a table, say what you want to predict, and a team of AI agents builds you an honest model. The agents
audit the data, block the columns that give the answer away, engineer and test features, compare and tune
models, explain them, and review each other's work. You get a report and a model you can use on new data.

**No API key? Use Autopilot.** The same pipeline runs as a fixed, deterministic recipe with no AI at all: free,
offline, and labelled as such in the report. AI agents mode (about 2 cents per run) adds judgement about what your
columns mean. [How the two compare](docs/AUTOPILOT_VS_AGENTS.md).

**Tools compute, agents decide.** Every number you see (scores, counts, SHAP values, thresholds) comes from
deterministic Python code, never from the language model. The agents choose which tools to run, read the
results, and write the explanations. Their prose may only cite numbers as references to saved tool outputs, and
code checks every reference.

![The welcome screen](docs/img/welcome.png)

![The simple results view after an Autopilot run](docs/img/dashboard.png)

## What you get

- **A leakage guard that does not depend on the LLM.** Columns that leak the target (measured by tools), identifiers
  and constants are excluded by code before the Principal agent even looks. Only an explicit, reasoned override can
  bring one back, and the report flags it in red.
- **A held-out test split that is used once.** It is created at upload and read exactly once, by the final
  evaluation, after the Critic agent has signed off. Model selection, tuning and SHAP never see it.
- **Made for a first visit.** The dashboard opens on a welcome screen, then walks through one step at a time:
  upload, check the preview, say the goal, pick the target, choose the mode, run. Results start as a short summary
  with the top drivers and the key decisions; *Show full analysis* opens everything else.
- **Chat with it** (AI agents mode). "Here's my data, predict which customers will cancel": it asks if the target
  is unclear, starts the run, then answers from the tool outputs. Every number in an answer is a chip that opens its
  evidence. "What happens without that column?" starts a new what-if run; the original is never changed. The chat
  cannot lift a leakage exclusion or read the held-out data, and it is off in Autopilot mode.
- **Segments when there is no target.** "Group my customers into segments" clusters the rows, chooses the number of
  groups by a fixed rule (separation against structure-free data, and stability under resampling), names and profiles
  each segment, and says plainly when there are no real groups. New rows can be assigned to the saved segments.
- **You stay in charge.** With *Let me check which columns get excluded* ticked (the default), the run pauses after the
  audit so you can approve or override every exclusion before any model is trained. The pause is saved to disk,
  so a restart loses nothing.
- **Auditable by design.** The agents' instructions are Markdown files in [playbooks/](playbooks/README.md).
  Extra guidance (rare class, dates, small data, a lending or hiring goal, ...) is added by code when a trigger is
  true, and the run records which, for whom and why. Every retry, fallback and skip is shown, with its reason.
  Each run writes a **model validation document**: data, exclusions with evidence, method, performance, the
  Critic's checklist, approvals, limitations and how to reproduce it
  ([example](docs/examples/model_validation_leaky_churn.md)).
- **A usable model.** The final pipeline (preprocessing + model) is saved with
  [skops](https://skops.readthedocs.io) and a model card. Upload a CSV in *Score New Data* to get predictions, the
  decision at the chosen threshold, and the top SHAP reasons for each row. The same is available at
  `POST /api/runs/{id}/predict`.
- **Messy real data is handled.** `$1,234.50`, `(1,200)`, `12.5%`, mixed date formats, blank / `N/A` / `?` cells
  and Yes/No flags are converted by code and recorded. New data and the exported script are converted the same
  way.
- **Reproducible.** Every run can be exported as a standalone `pipeline.py` (pandas + scikit-learn) that rebuilds the
  same split, folds and features and prints its CV score next to the recorded one.

### Screenshots

| Review the decisions before any model is trained | Overriding a leakage exclusion needs a reason |
|---|---|
| ![The run paused for review](docs/img/review_pending_telco.png) | ![Override with a typed reason](docs/img/review_override.png) |
| **The override is flagged in red in the report** | **Score new data with the saved model** |
| ![Red override alert in the report](docs/img/report_override_alert.png) | ![Predictions with SHAP reasons per row](docs/img/score_new_data.png) |
| **Chat: every number is a chip that opens its evidence** | **Segment map and profiles** |
| ![Chat describing segments with reference chips](docs/img/chat_segments.png) | ![Scatter and profile heatmap of four segments](docs/img/clustering_profiles.png) |
| **Uniform noise: "no meaningful segments"** | |
| ![The no-structure result](docs/img/clustering_noise.png) | |

The override example is a demo on the synthetic `leaky_churn` benchmark, whose `churn_risk_score` column is a
planted leak. Keeping it shows what an override looks like; it is not a recommendation.

## Quick start

You need Python 3.12 or 3.13. **No API key is needed** for Autopilot mode. For AI agents mode add a key for at
least one provider: the default profile `claude_dev` (Claude Haiku) costs about 2 cents per run; the free Groq and
Gemini tiers also work, but they are slower and rate-limited.

**Windows (PowerShell):**

```powershell
git clone <this repo> ; cd BIA686_DS_Agent_Workbench
powershell -ExecutionPolicy Bypass -File scripts\start.ps1
```

**macOS / Linux:**

```bash
git clone <this repo> && cd BIA686_DS_Agent_Workbench
./scripts/start.sh
```

The script installs [uv](https://docs.astral.sh/uv/) if it is missing and syncs the virtual environment. On the
first run it creates `.env` from `.env.example`. It then reports which API keys are set (never their values),
starts the dashboard at <http://127.0.0.1:8000/> and opens your browser. For AI agents mode, put a key in `.env`:

```
ANTHROPIC_API_KEY=...      # or GROQ_API_KEY / GEMINI_API_KEY
```

Then upload a CSV / Parquet / Excel file (or try a sample dataset), say what you want to predict, choose
**Autopilot** or **AI agents**, and press **Run**.

**Docker (optional):** `docker compose up --build`, then open <http://localhost:8000/>. The image contains no
secrets. `.env` is mounted read-only at runtime, and runs persist in `./runs`.

**Command line:**

```powershell
uv run python scripts/run_agents.py --data data/benchmarks/leaky_churn.csv --goal "predict which customers will churn" --target churned --profile autopilot
```

## How it works

```mermaid
flowchart LR
    U([You: data + goal]) --> UI[Web dashboard<br/>ui/web]
    UI <--> API[FastAPI<br/>dsagent.api]
    API --> SVC[dsagent.service<br/>background runs]
    SVC --> G

    subgraph G[LangGraph run, dsagent.agents]
        direction LR
        P1[Principal<br/>plan] --> DA[Data Auditor<br/>profile + quality]
        DA --> P2[Principal<br/>review]
        P2 --> HR{{Human review<br/>pause / resume}}
        HR --> FE[Feature<br/>Engineer]
        FE --> MB[Model Builder<br/>compare + tune]
        MB --> EX[Explainer<br/>SHAP]
        EX --> CR[Critic]
        CR -- reopen once --> FE
        CR -- sign-off --> FINAL[Final held-out<br/>evaluation]
        FINAL --> REP[Report +<br/>saved model]
    end

    G -- typed tool calls --> T[dsagent.tools / core<br/>polars, sklearn, LightGBM,<br/>XGBoost, Optuna, SHAP, Plotly]
    G -- LLM calls --> L[dsagent.llm<br/>LiteLLM adapter: profiles,<br/>fallback, rate limits, cost]
    T --> R[(runs/&lt;id&gt;/<br/>state, outputs, charts,<br/>model, report)]
```

What happens when a step fails (retry, fall back, skip or stop) is set per step in
[config/orchestrator.yaml](config/orchestrator.yaml).

- **Principal** plans the run, reviews the audit, and fills in the report template. It is the only agent that
  may trigger the single held-out evaluation.
- **Data Auditor**: profiling, data quality and leakage screens.
- **Feature Engineer**: proposes feature sets in a declarative DSL (never raw code) and keeps one only if it beats
  the baseline by more than one standard error.
- **Model Builder**: baselines, random forest, LightGBM and XGBoost on identical folds, validation curves and
  Optuna (CPU, `n_jobs=2`).
- **Explainer**: SHAP, globally and per row.
- **Critic**: checks that every number traces to a tool output and that no leak got through, then signs off,
  reopens one step, or blocks the run.

The design, the rules and the decisions behind them are in [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md) and
[CLAUDE.md](CLAUDE.md).

## Results

**Real data** (six public OpenML tables, profile `claude_dev`, one run each; details in
[docs/REAL_DATA_RESULTS.md](docs/REAL_DATA_RESULTS.md)):

| Dataset | Rows | Metric | Model | CV on train | Held-out | Naive AutoML held-out | Time | Cost |
|---|---|---|---|---|---|---|---|---|
| adult (income) | 48,842 | ROC AUC | XGBoost | 0.929 ± 0.003 | **0.930** | 0.930 | 6.5 min | $0.019 |
| credit-g | 1,000 | ROC AUC | Logistic regression | 0.789 ± 0.021 | **0.760** | 0.723 | 3.1 min | $0.017 |
| bank-marketing | 45,211 | ROC AUC | XGBoost | 0.800 ± 0.007 | **0.808** | 0.934 ⚠ | 5.3 min | $0.017 |
| california_housing | 20,640 | RMSE | LightGBM | 46,285 ± 1,101 | **45,894** | 47,887 | 3.6 min | $0.014 |
| telco churn | 7,043 | ROC AUC | XGBoost | 0.851 ± 0.010 | **0.849** | 0.833 | 4.2 min | $0.016 |
| messy adult | 48,842 | ROC AUC | XGBoost | 0.928 ± 0.002 | **0.929** | 0.929 | 6.3 min | $0.017 |

*Naive AutoML* means default LightGBM on every column, with no leakage handling. ⚠ On bank-marketing it scores
higher only because it uses `duration`, the call length, which is known only after the call. The Principal
excluded that column. The messy file scores like the clean one because its text-encoded numbers and dates are
repaired at upload.

**Synthetic benchmarks with planted problems** (8 runs, `evals/results/phase4b/scorecard.md`): 7/7 planted
problems detected, 100% of leaky columns excluded, 0 wrongly excluded columns, 100% of numbers verified, the
Critic signed off on every run, and every held-out score was within two fold standard deviations of CV. Cost:
$0.018 and 2.8 minutes per run. On the leaky datasets the naive baseline reports a CV score about 0.31 higher
than the honest pipeline, all of it from the leak.

**Clustering benchmarks with known structure** (`evals/results/phase9-clustering/clustering.md`). ARI is the
adjusted Rand index against the planted labels (1.0 is a perfect match):

| Dataset | True k | Autopilot: k / ARI | `claude_dev`: k / ARI | `claude_dev` cost |
|---|---|---|---|---|
| 4 well-separated customer segments | 4 | 4 / 1.000 | 4 / 1.000 | $0.014 |
| 3 overlapping segments | 3 | 3 / 0.904 | 3 / 0.904 | $0.009 |
| Uniform noise | none | "no meaningful clusters" | "no meaningful clusters" | $0.009 |

The two modes pick the same clusters because the number of groups is chosen by code; the AI agents add the
segment names and descriptions.

## Development

```powershell
uv sync                       # dependencies (dev tools included)
uv run pytest                 # fast tests: no network, no API keys (a scripted fake LLM plays every agent)
uv run pytest -m slow         # slower end-to-end tests
uv run ruff check .           # lint
uv run python scripts/run_real_data.py   # the real-data benchmark (uses your API key, about $0.10)
uv run python scripts/run_evals.py --help  # the synthetic-benchmark eval harness
uv run python scripts/run_cluster_evals.py # clustering benchmarks, autopilot + claude_dev (about $0.05)
```

CI ([.github/workflows/ci.yml](.github/workflows/ci.yml)) runs ruff and the fast tests on every push, with no
API keys.

Layout: `src/dsagent/{core,tools}` are the deterministic engine. They have no dependency on the UI or on any LLM
provider. `agents` holds the LangGraph nodes and agent runtime, `llm` the single LiteLLM adapter, `api` the
FastAPI app, and `service` the thin layer the UI and API call. `ui/web` is the dashboard (no build step;
vendored JS so it works offline). Model and run settings live in `config/llm.yaml` and `config/limits.yaml`.

## Limitations

- **Tabular, one table.** Binary, multiclass, regression and clustering. No joins, no time-series forecasting, no
  text or image features (free-text columns are skipped).
- **Segments are descriptions, not facts.** Clustering has no held-out test. The rule is conservative about noise,
  but on overlapping groups the right number is a judgement; check the segments against what you know.
- **Laptop-sized.** Above 100k rows the data is sampled (seeded, stratified). CPU only, 2 threads, at most 30
  Optuna trials.
- **Semantic leaks rest on judgement.** The code-enforced guard catches leaks that tools can measure (a
  near-perfect single-feature score, post-event timestamps, target-like names). A column that leaks because of
  *when* it is known (like `duration` in bank-marketing) is caught only if an agent or you recognize it. That is
  what the review step is for.
- **No authentication.** The dashboard is a local tool. Do not expose it to the internet as is; the Docker setup
  binds to localhost.
- **LLM variance.** Runs are not byte-for-byte reproducible across providers or models. The numbers are, because
  tools compute them with fixed seeds.

## Roadmap

- CatBoost and HistGradientBoosting; more tuning parameters; SHAP dependence plots.
- Time-aware validation for forecasting goals, and grouped CV for repeated entities.
- A sandboxed custom-transform step (subprocess now; Docker with no network before any public deployment).
- Authentication and multi-user run isolation for a hosted version.
- Drift checks when scoring new data (compare new rows with the training profile).

## Credits and license

MIT. This project uses open-source dependencies only. See [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md). The
[business-science/ai-data-science-team](https://github.com/business-science/ai-data-science-team) project was a
design reference; no code was copied from it.
