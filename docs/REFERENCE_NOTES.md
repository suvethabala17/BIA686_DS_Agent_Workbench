# Reference notes — business-science/ai-data-science-team

The source is cloned in `reference/ai-data-science-team/` (gitignored). This is a **reference only**: we import
nothing from it and copy no code. Credit and license are in `THIRD_PARTY_NOTICES.md`. Read on 2026-11-17 from the
`master` branch.

Summary: the reference repo is a LangChain/LangGraph "team of agents" built around **LLM-generated pandas code**
and **H2O AutoML**, with data passed through graph state as dicts. Its best ideas are its process discipline:

- a closed plan vocabulary,
- deterministic step routing with loop guards,
- dataset lineage,
- text plus artifact tool outputs.

Our main changes come from the CLAUDE.md rules:

- typed tools that compute everything,
- agents that only see summaries,
- data that lives on disk rather than in state,
- a protected held-out split,
- one LiteLLM adapter.

---

## 1. `ai_data_science_team/utils/sandbox.py` — subprocess code execution

**What it does**

- Builds a runner script as a string and runs it with `subprocess.run([sys.executable, "-c", script])`.
- Sends `{code, function_name, data, data_format, memory_limit_mb}` as JSON on stdin and reads
  `{result, error}` JSON from stdout.
- Inside the child process it does four things:
  - It rejects blocklisted imports (`os`, `sys`, `subprocess`, `socket`, `pathlib`, `ctypes`, …) with an AST walk
    plus an `__import__` hook.
  - It runs `exec(code)` with a reduced `__builtins__` that omits `open`, `exec`, and `eval`.
  - It monkeypatches `socket` to block network access.
  - It applies `resource.setrlimit` memory and file-descriptor caps (POSIX only).
- After that, it rebuilds a DataFrame from the JSON dict, calls the named function, and JSON-serializes the result.
- The parent enforces a timeout, strips the environment to `PATH`/`PYTHONPATH`, and returns `(result, error)`
  without raising.

**Reuse as a pattern**

- Run generated code **out of process**, with a JSON control protocol and a `(result, error)` return that never
  raises.
- The "code must define function `f(df)`" contract, a parent-side timeout, a stripped environment, and returning
  the traceback text as data that the agent can use to repair its code.

**What we do differently**

- **We treat it as crash isolation, not security.** Its blocklist is easy to bypass. `getattr`, `type`, and
  `object` stay in the builtins, and dunder traversal (`().__class__.__base__.__subclasses__()`) needs no builtins
  at all. The `pd` and `np` modules handed to the code give full file I/O (`pd.read_csv`, `DataFrame.to_csv`) and
  reach other modules through their attributes. CLAUDE.md therefore requires Docker before public deployment. Our
  in-process defenses (an AST **allowlist**, no `getattr`/`open`/`exec` in builtins, no network) are defense in
  depth only.
- **Windows:** `resource` doesn't exist, so on our dev machine its memory cap is silently a no-op. We add a psutil
  watchdog that polls the child's RSS and kills the process tree when it goes over `sandbox.memory_limit_mb`.
  `subprocess.run(timeout=…)` kills only the direct child, so we kill the whole process tree. We also pass
  `SYSTEMROOT` and `TEMP`, because Python on Windows can fail to start with an environment stripped to `PATH`.
- **Data transport:** it serializes the whole DataFrame to a JSON dict-of-dicts on stdin. For 100k rows on a 12 GB
  laptop that is slow and memory-heavy. We write parquet to `runs/<run_id>/sandbox/in.parquet` and pass only the
  path. The output also comes back as parquet plus a small JSON status message.
- **Execution bug to avoid:** `exec(code, globals, locals)` with *separate* dicts puts top-level imports and helper
  functions into `locals`. Function bodies look names up in `globals`, so a helper or a module imported at the top
  raises `NameError`. We use a single namespace dict.
- We use a real module (`python -I -m dsagent.core.sandbox_runner`) instead of a `-c` string, so it can be linted
  and tested. `-I` isolated mode ignores `PYTHONPATH` and the user's site-packages.
- The result is a Pydantic `SandboxResult` (status, error type, stdout/stderr tails, seconds, peak MB, output
  path). Any numbers are recomputed by deterministic tools afterward. Printed numbers are never trusted.
- **Scope:** our MVP doesn't need generated code. Feature engineering uses a declarative `FeatureSpec` DSL applied
  by a tool, and the sandbox exists only for a later "custom transform" option.

---

## 2. `ai_data_science_team/agents/workflow_planner_agent.py` — planning

**What it does**

- A `WorkflowPlannerAgent` prompts the LLM with a fixed list of executable step IDs (`load`, `merge`, `sql`,
  `wrangle`, `clean`, `eda`, `viz`, `feature`, `model` (H2O), `evaluate`, `mlflow_log`, …). It asks for JSON only:
  `{steps, target_variable, questions, notes}`.
- It parses the reply with `json.loads`. If that fails, it falls back to a greedy regex `\{.*\}`.
- It normalizes types, drops step IDs outside the allowed set, and dedupes the steps.
- If `model` or `evaluate` is planned without a target, it **removes those steps and asks for the target**.
- A `proactive_workflow_mode` flag decides between a minimal plan and a full end-to-end plan.

**Reuse as a pattern**

- A **closed step vocabulary**, with unknown steps dropped by code.
- The plan has the shape *steps + questions + notes*. When required info is missing, the planner asks and omits
  the dependent steps instead of guessing.
- Post-validation enforces preconditions in **code**, not just in the prompt.
- A bias toward a minimal plan, with an explicit "full workflow" mode.

**What we do differently**

- The plan is a **Pydantic `Plan`** with a `StepKind` enum, requested through tool/JSON-schema structured output
  via `dsagent.llm`. On a validation error we make one repair retry. We don't scrape replies with a greedy regex,
  which can span several JSON objects or pick up prose.
- Dependencies are a **DAG defined in code** (`profile → quality → features → modeling → tuning → explain →
  critique → final_evaluation → report`). `validate_plan()` inserts missing prerequisites and rejects illegal
  orderings. For example, `final_evaluation` can never come before `critique`, and nothing can follow `report`
  except a new plan version.
- **The LLM doesn't pick the target or task type from nothing.** Profiling tools produce ranked target candidates
  and a deterministic task-type detection. The principal chooses from those candidates or asks the user.
- The planner's context is `RunState.view_for("principal")`, a tool-computed summary. It is never data, and never
  a list of `has_*` booleans that the LLM has to interpret.
- The planner is part of the **principal** agent, not a separate agent, which saves one LLM call per turn on the
  free-tier budget.
- The plan is versioned. The critic can reopen steps, and that creates `plan.version += 1` instead of an
  overwrite.
- No H2O step. Modeling and tuning use sklearn, LightGBM, XGBoost, CatBoost, and Optuna.

---

## 3. `ai_data_science_team/multiagents/supervisor_ds_team.py`

This section covers `SupervisorDSState`, `supervisor_node`, and the dataset registry functions only.

### 3a. `SupervisorDSState` (TypedDict)

**What it is:** a LangGraph state with these fields:

- `messages` (with a custom merge reducer)
- routing fields: `next`, `last_worker`
- request tracking: `handled_request_id`, `handled_steps`, `attempted_steps`
- the plan: `workflow_plan`, `workflow_plan_request_id`, `target_variable`
- a dataset registry: `datasets`, `active_dataset_id`, `active_data_key`
- many data slots holding **full data as dicts**: `data_raw`, `data_sql`, `data_wrangled`, `data_cleaned`,
  `feature_data`
- per-stage artifacts: `eda_artifacts`, `model_info`, `eval_artifacts`, `mlflow_artifacts`, `artifacts`

**Reuse:**

- One shared state object.
- Explicit per-request tracking of steps (*handled* vs. *attempted*).
- A plan stored in state.
- An active-dataset pointer.

**What we do differently:**

- `RunState` is a **Pydantic model with typed sub-models** (`DatasetMeta`, `Plan`, `Finding`, `Experiment`,
  `Artifact`, …). We use no `Dict[str, Any]` slots.
- **No data in state.** Dataframes live as parquet under `runs/<run_id>/data/`, and state holds only references
  plus hashes. This keeps checkpoints small. It also enforces "agents never receive raw dataframes": nothing in
  state *can* leak rows into a prompt.
- Step status lives on each `PlanStep` (`pending/running/done/failed/skipped/reopened`, plus `attempts`). It is
  set by the specialist that ran the step, not inferred later.

### 3b. `supervisor_node`

**What it does (about 700 lines, one function)**

- Hydrates missing data slots from artifacts.
- Assigns message IDs and parses intents from keywords, with an optional LLM intent parser.
- Detects a new user request by its message ID and resets the handled/attempted steps.
- Handles "use dataset X / use cleaned / use sql" switching with substring and regex matching.
- Calls the workflow planner for multi-step requests (proactive mode, or 3+ intents). If the planner returns
  only questions, it **returns them to the user and stops**.
- Marks steps done by checking `last_worker` together with "is that stage's state slot non-null".
- Walks the planned steps in order and routes to the first unhandled one, with two guards:
  - It **refuses to re-attempt a step** that was attempted but not completed, which ends the run and prevents
    loops.
  - It reroutes to the loader if a data-dependent step has no data.
- If no step matched, it falls back to an LLM router (`supervisor_chain`), followed by keyword-based overrides.

**Reuse as a pattern**

- **Deterministic, plan-driven routing**: route to the first unfinished step, use an *attempted ≠ handled* loop
  guard, and finish when every step is handled.
- The "ask and stop" path when the plan needs user input.
- Data-readiness guards before data-dependent steps.

**What we do differently**

- Routing is a **small pure function** `route(state) -> node_name`, unit-tested without an LLM. It uses only plan
  statuses, the dependency DAG, attempt counts, and budgets. There is **no LLM fallback router** and there are no
  keyword heuristics. Substring checks like `"use sql" in lower` misfire easily, for example on "don't use sql".
- Completion is **explicit**. "Slot non-null" can be stale from an earlier request, which would wrongly mark a
  step done. Our specialist sets `status="done"` only after its required tool outputs exist.
- `max_attempts` per step plus run-level budgets (graph steps, LLM requests, wall clock) replace "attempted once →
  FINISH". A failed step can get a bounded retry with the error summary in context.
- `logging` instead of `print`. The node gets no hidden state hydration from artifacts.
- Dataset switching (if we support it) is an API/UI action that calls a core function, not chat parsing.

### 3c. Dataset registry (`_dataset_meta`, `_ensure_dataset_registry`, `_register_dataset`, `_prune_datasets`, `_get_active_data`)

**What it does**

- `_dataset_meta` computes the shape, the column list, a sorted `{name, dtype}` schema, a `schema_hash` (sha256),
  and a `fingerprint`. The fingerprint is a sha256 of `hash_pandas_object` over the **first 200 rows** only.
- `_register_dataset` adds an entry `{id: "<stage>_<uuid8>", label, stage, data, shape, columns, schema,
  schema_hash, fingerprint, created_ts/at, created_by, provenance, parent_id(s)}` and optionally makes it active.
- `_ensure_dataset_registry` bootstraps entries from the legacy state slots and picks a default active dataset.
- `_prune_datasets` keeps the 10 newest.
- `_get_active_data` resolves the active dataset, with fallbacks.

**Reuse as a pattern**

- **Lineage and provenance per dataset version**: stage, `created_by`, `parent_ids`, source info, a schema hash,
  and a content fingerprint.
- Stable IDs with a stage prefix.
- A registry cap to bound memory.

**What we do differently**

- **Entries store a path, not `data`.** `DatasetRef {id, stage, path, sha256, schema_hash, n_rows, n_cols,
  parent_ids, created_by(tool), created_at}` lives in RunState.
- The fingerprint is the **full-content** sha256: streamed file bytes, or polars row hashes over all rows, which is
  cheap at ≤ 100k rows. A 200-row fingerprint says two datasets are identical whenever their first 200 rows match.
- We **never prune** the raw, train, or test datasets, or anything an `Experiment` references. Pruning by recency
  could evict a lineage parent, and with it the evidence trail.
- The registry knows each dataset's **split role** (`raw | train | test | derived_train`). Tools refuse
  `role=test` except for `final_holdout_evaluation`. The reference has no held-out concept.
- Registration happens inside tools: every tool that writes a dataset registers it. Agents don't register
  datasets.

---

## 4. `ai_data_science_team/tools/eda.py` — EDA tool ideas

**What it does:** LangChain `@tool` functions that take `data_raw` through `InjectedState` (a dict that becomes a
DataFrame on each call):

- `explain_data`: a narrative text summary that includes **30 sample rows** and `describe()`/`info()` output.
- `describe_dataset`: `df.describe(include="all")` returned as an artifact.
- `visualize_missing`: missingno matrix, bar, and heatmap charts as base64 PNGs.
- `generate_correlation_funnel`: binarizes features with pytimetk, correlates them with a chosen target level, and
  returns plotnine PNG + Plotly JSON.
- `generate_sweetviz_report`: an HTML report written under `./pipeline_reports`, with a NumPy 2 monkeypatch.
- `generate_dtale_report`: starts a D-Tale web server.

Every tool returns `content_and_artifact`: a short text for the LLM and a structured artifact for the app.

**Reuse as a pattern**

- **The content/artifact split.** A small summary goes to the agent, and the full structured payload goes to the
  UI and report. This maps directly onto our `summary` + `output_id` design.
- Docstrings with "when to use" guidance for the LLM, which helps tool selection.
- **The correlation-funnel idea**, a quick target-association screen: bin numerics, one-hot categoricals, and
  correlate each binary feature with the target. We'll implement it ourselves (polars + numpy) next to mutual
  information, with no pytimetk dependency.
- Missingness visualization and sampling before plotting.
- Guarded optional imports that fail with a clear install message.

**What we do differently**

- **No sample rows to the LLM.** `explain_data` puts raw rows in the prompt, which breaks our rule. Our profiler
  sends per-column, tool-computed stats, plus top-k category values with counts. Even those are truncated and
  checked for PII-like columns (`id_like`, emails) before going into a prompt.
- Plain typed functions with **Pydantic I/O**, independent of LangChain. A thin adapter in `dsagent.agents` turns
  them into tool schemas, so the tools run and test with no LLM or graph.
- Typed per-column profiles instead of `describe(include="all")`, which mixes numeric and categorical stats into a
  NaN-heavy table. Computation uses polars/duckdb.
- **Charts are Plotly JSON** from `tools.charts`, consistent across UI and report. We use no matplotlib or
  missingno PNGs and no plotnine.
- **Leaving out** Sweetviz (it needs a NumPy 2 monkeypatch) and D-Tale (it starts an unauthenticated server).
  Neither fits a deployable API.
- Outputs are written under `runs/<run_id>/artifacts/`, never into the current working directory.
- Profiling runs on the **train split**. Target-association stats are never computed on test.
- We add leakage-oriented profiling that the reference lacks: ID-like detection, near-perfect single-feature
  scores, and datetime-after-target checks.

---

## 5. `ai_data_science_team/tools/mlflow.py` — MLflow logging

**What it does:** about 20 LangChain tools around MLflow:

- `_resolve_active_run` reuses the active run. If a *different* run is active, it **ends that run** and
  starts/resumes the requested one.
- Logging tools for tags, params, metrics (coerced to float, **silently dropping** non-numeric values), tables,
  dicts, figures (Plotly → `log_figure`, with a dict fallback), and artifacts.
- Search tools for experiments, runs, and registered models.
- `mlflow_predict_from_run_id`: loads a pyfunc model from a run.
- `mlflow_launch_ui` / `mlflow_stop_ui`: start the UI in a subprocess, and stop it by **killing whatever PID listens
  on the port** (psutil).
- Model-registry operations, including stage transitions.

**Reuse as a pattern**

- A small set of logging primitives (params, metrics, tags, dict, table, figure, artifact) that return the `run_id`
  in their output.
- Float coercion of metrics, and logging Plotly figures directly.
- Markdown-table rendering of run search results for compact summaries.

**What we do differently**

- **Logging is not an agent decision.** `core.tracking` is called by the modeling and tuning tools themselves.
  Every `Experiment` is logged with its params, CV metrics, feature-spec JSON, and charts. The LLM never chooses
  whether or what to log, so tracking stays complete and reproducible.
- **Explicit runs.** We use `MlflowClient` with explicit `run_id`s, or `with mlflow.start_run(...)` per experiment,
  with one parent run per RunState and child runs per experiment. Ending an unrelated active run implicitly, as
  `_resolve_active_run` does, causes surprising cross-talk.
- An Optuna study is logged as **one** child run with a trials table and the Optuna plots, not 50 runs. That keeps
  local overhead low.
- Non-numeric metrics **raise** an error, or record a `RunWarning`, instead of being dropped silently.
- **No process-control tools for agents.** No launching or killing UIs, no killing PIDs on ports. The MLflow UI is
  started by the user (`uv run mlflow ui`).
- No prediction from arbitrary run IDs: it unpickles models. Prediction loads only models produced by this run.
- Registry: none for the MVP. If we add it later, we'll use MLflow 3 **aliases**, not stage transitions.
- The tracking URI comes from config. It defaults to a local store under `mlruns/` (gitignored).
