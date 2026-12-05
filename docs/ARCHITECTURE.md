# Architecture — BIA686 DS Agent Workbench

Status: Phases 0-6 built (tools, runtime, all six agents, final evaluation and report, eval harness and
scorecard, API and web dashboard, real-data hardening, saved model and scoring, human review, start scripts, CI).
Updated for the trimmed plan. Everything here follows the rules in `CLAUDE.md`. If the two
disagree, `CLAUDE.md` wins.

**Schedule:** target finish **2026-11-24**; the official course deadline is about 2026-12-10. To make the target,
scope is trimmed to **Principal + 5 specialists** (Data Auditor, Feature Engineer, Model Builder, Explainer,
Critic). Everything cut is collected in section 11, "Future roadmap (post-deadline)".

## 1. Core idea

**Tools compute, agents decide.**

- **Tools** are deterministic Python functions. Each one has a Pydantic input model, a Pydantic output model, a
  docstring, and a pytest test. They do all statistics, model fitting, metrics, and charts, and they run with no
  LLM.
- **Agents** are LLM-driven LangGraph nodes. They choose which tool to call with which inputs, interpret tool
  outputs, and write prose. They never see raw data and never produce numbers of their own.
- **RunState** is a Pydantic object that is the single shared memory of a run. Agents read a compact, role-specific
  *view* of it. Only tools write numbers into it.

```
           ┌───────────── ui/ (Streamlit) ─────────────┐
           │                                           │
           ▼                                           │
     dsagent.api (FastAPI)  ── start run / poll / fetch artifacts
           │
           ▼
   ┌─────────────── dsagent.agents (LangGraph) ───────────────┐
   │  Principal ──► DataAuditor ─► FeatureEngineer             │
   │     ▲   │      ModelBuilder ─► Explainer ─► Critic        │
   │     │   └────► (Principal fills the report template)      │
   │     └──── route(RunState) = pure function of plan status  │
   └──────────────┬──────────────────────────┬────────────────┘
                  │ tool calls (typed)        │ LLM calls
                  ▼                           ▼
        dsagent.tools / dsagent.core      dsagent.llm (LiteLLM adapter)
        (polars, duckdb, sklearn,         profiles from config/llm.yaml,
         LightGBM, XGBoost, CatBoost,     fallback, cache, rate limit,
         Optuna, SHAP, Plotly, MLflow)    usage accounting
                  │
                  ▼
        runs/<run_id>/  (parquet splits, tool outputs, charts, MLflow)
```

Dependency direction: `ui → api → agents → {tools, core, llm}` and `tools → core`. `core` and `tools` import
nothing from `agents`, `llm`, `api`, or `ui`.

## 2. Lifecycle of a run

1. **Upload** (`core.loading`): read CSV/Parquet/Excel with polars. Compute the file's sha256, infer the schema,
   and enforce `limits.yaml` (above `max_rows`, sample with a seed, stratified when possible, and add a Warning).
2. **Goal intake**: the user's goal text, plus an optional target column and metric. If they're missing, the
   principal asks for them (an "ask, don't guess" step).
3. **Split once** (`core.splitting`): create the held-out **test** split (stratified for classification,
   time-ordered if the user flags a time column). Write `train.parquet` and `test.parquet` under
   `runs/<run_id>/data/`. Store only `SplitInfo` (sizes, hashes, seed, strategy) in RunState. From here on, the
   test path is reachable only through `core.splitting.load_test_for_final_eval()`. It raises an error unless the
   current step is `final_evaluation` and the final evaluation hasn't happened yet.
4. **Plan**: the principal produces a `Plan`, a list of `PlanStep`s from a closed `StepKind` vocabulary. A
   deterministic `validate_plan()` adds missing prerequisites (e.g. `profile` before `quality`) and rejects
   unknown or illegal steps.
5. **Execute**: `route(state)` picks the next pending step whose dependencies are done and dispatches it to that
   step's specialist. The specialist calls tools, writes `Finding`s, `Experiment`s, and `Artifact`s, and sets the
   step's status.
6. **Critique**: the critic reviews findings and experiments and can reopen steps (bounded by `max_reopens`).
7. **Final evaluation**: one call, by the Principal (after critic sign-off), on the frozen best pipeline against
   the held-out test split.
8. **Report**: a Markdown/HTML report built from a template that the **Principal** fills (there is no separate
   Reporter agent). Every number in it is a placeholder resolved from tool outputs.

Guards: a maximum number of graph steps per run, a maximum number of attempts per step, an LLM request budget per
run (from the adapter's `UsageSummary`), and a wall-clock budget.

## 3. Agents and the tools they may call

Each agent gets **only** its allowed tool list (tool schemas generated from the Pydantic input models). A tool
call outside that list is rejected by the agent runtime, not by the prompt. All tools below are planned. None are
implemented in Phase 0.

| Agent | Responsibility | Allowed tools |
|---|---|---|
| **Principal** (supervisor) | Understand the goal. Pick the task type and metric from tool-provided candidates. Write and revise the plan. Ask the user clarifying questions. Decide when the run is done. **Fills the report template** and makes the one final-evaluation call after critic sign-off. | `core.state.summarize_run`, `core.plan.validate_plan`, `tools.profiling.suggest_targets`, `tools.profiling.detect_task_type`, `core.metrics.list_metrics_for_task`, `tools.modeling.final_holdout_evaluation` (callable once; needs critic sign-off), `tools.reporting.render_report` (template; the LLM writes narrative containing `{{ref:<output_id>.<field>}}` placeholders, which the tool resolves), `tools.reporting.export` |
| **Data Auditor** (profiling + quality merged) | Describe the data and find problems before modeling. | Profiling: `tools.profiling.profile_dataset`, `tools.profiling.target_distribution`, `tools.profiling.association_with_target`, `tools.charts.histogram`, `tools.charts.bar_top_k`, `tools.charts.missingness_matrix`, `tools.charts.correlation_heatmap`. Quality/leakage: `tools.quality.duplicates`, `constant_and_near_constant`, `id_like_columns`, `high_cardinality`, `outliers`, `type_inconsistencies`, `single_feature_leakage_screen` (CV score of each feature alone vs. target on train; near-perfect = suspect), `temporal_leakage_check`, `target_proxy_names` (name heuristics, reported as "possible") |
| **Feature Engineer** | Propose feature sets as a declarative `FeatureSpec` (a JSON DSL of allowed transforms), never raw code. | `tools.features.validate_feature_spec`, `tools.features.build_pipeline` (sklearn `ColumnTransformer`; impute, scale, one-hot, in-fold target encoding, datetime parts, log, ratios, interactions, drop), `tools.features.evaluate_feature_set_cv` (CV on train only), `tools.features.drop_columns`. *Later:* `core.sandbox.run_custom_transform` for a user-approved custom transform, in a subprocess |
| **Model Builder** (modeling + tuning merged) | Baselines, model-family comparison, and the evidence for how many trees / how deep / how many leaves. | `tools.modeling.baseline`, `tools.modeling.train_cv` (families: linear, random forest, LightGBM, XGBoost; `n_jobs=2`, CPU; same seeded folds for every model), `tools.modeling.leaderboard`, `tools.charts.leaderboard_bar`, `tools.charts.confusion_matrix_cv`, `tools.charts.roc_curve` (binary, out-of-fold), `tools.charts.residuals_cv`; `tools.tuning.validation_curve` (`n_estimators`, `max_depth`, `num_leaves`), `tools.tuning.learning_curve`, `tools.tuning.optuna_search` (<= 30 trials, timeout, pruning, CV on train), `tools.tuning.optuna_plots` (optimization history, parameter importances), `tools.tuning.recommend_from_curve` (deterministic one-standard-error rule: simplest setting within 1 SE of the best CV score), `tools.tuning.overfit_gap` |
| **Explainer** | Explain the chosen model. | `tools.explain.shap_global` (TreeExplainer on a sample; mean \|SHAP\|), `tools.explain.shap_local` (k out-of-fold rows, returned as feature contributions, not raw rows), `tools.charts.shap_bar`, `tools.charts.shap_beeswarm` |
| **Critic** | Adversarial review. Check that claims are backed by evidence and that the methodology is sound. Can reopen steps. | `core.state.summarize_run`, `tools.critique.verify_numbers` (every number in a draft must trace to a tool output id/field), `tools.critique.leakage_checklist`, `tools.critique.methodology_checklist` (test split untouched, CV only on train, tuning budget respected, baseline beaten by a CV-stable margin), `tools.tuning.overfit_gap` |

Supporting, non-agent services (called by tools or the runtime, never chosen by an LLM):

- `core.tracking`: MLflow logging. Every `Experiment` is logged automatically. An agent never decides whether to log.
- `core.sandbox`: subprocess executor for any LLM-generated code (see §6).
- `dsagent.llm`: the adapter (see §5).

### What an agent sees

`RunState.view_for(agent)` returns compact JSON: the goal, the plan with statuses, dataset metadata (column names,
types, and *tool-computed* summary stats), relevant findings, warnings, and the top-k experiments. Large tool outputs
are referenced by `output_id`. The agent gets a short `summary` field, and the full payload stays on disk for the UI
and the report. Raw dataframes, sample rows, and the test split never go into a prompt.

## 4. RunState (shared Pydantic object)

A sketch of the Phase 1 target (`src/dsagent/core/state.py`). All models are Pydantic v2 with `extra="forbid"`.

```python
class ColumnMeta(BaseModel):
    name: str
    dtype: str                         # polars dtype string
    semantic_type: Literal["numeric", "categorical", "boolean", "datetime", "text", "id_like", "unknown"]
    n_missing: int
    n_unique: int
    # filled by profiling tools; never by an LLM

class SplitInfo(BaseModel):
    strategy: Literal["stratified", "random", "time"]
    test_size: float
    seed: int
    n_train: int
    n_test: int
    train_sha256: str
    test_sha256: str
    created_at: datetime
    final_eval_done: bool = False      # flipped exactly once, by final_holdout_evaluation

class DatasetMeta(BaseModel):
    dataset_id: str
    filename: str
    sha256: str
    n_rows_original: int
    n_rows_used: int
    n_cols: int
    sampled: bool
    columns: list[ColumnMeta]
    target: str | None
    task_type: Literal["binary", "multiclass", "regression"] | None
    split: SplitInfo | None

class UserGoal(BaseModel):
    text: str
    target: str | None = None
    metric: str | None = None          # must be in core.metrics registry for task_type
    constraints: list[GoalTarget | str] = []  # parsed targets (Phase 5c) and free text, e.g. "interpretable model"

class StepKind(StrEnum):
    profile = "profile"
    quality = "quality"
    features = "features"
    cluster = "cluster"                # clustering runs only (Phase 9)
    modeling = "modeling"
    tuning = "tuning"
    explain = "explain"
    critique = "critique"
    final_evaluation = "final_evaluation"
    report = "report"

class PlanStep(BaseModel):
    id: str
    kind: StepKind
    agent: str
    depends_on: list[str] = []
    status: Literal["pending", "running", "done", "failed", "skipped", "reopened"] = "pending"
    attempts: int = 0
    rationale: str = ""

class Plan(BaseModel):
    version: int = 1
    steps: list[PlanStep]
    questions: list[str] = []          # for the user; run pauses if non-empty and blocking
    notes: list[str] = []

class EvidenceRef(BaseModel):
    output_id: str                     # ToolCallRecord.output_id
    field: str                         # JSON path within that output

class Finding(BaseModel):
    id: str
    agent: str
    category: Literal["profile", "quality", "leakage", "feature", "model", "tuning", "explain", "critique"]
    severity: Literal["info", "low", "medium", "high", "critical"]
    title: str
    detail: str                        # prose; numbers appear only as {{ref:...}} placeholders
    evidence: list[EvidenceRef]

class RunWarning(BaseModel):
    code: str                          # e.g. "SAMPLED_ROWS", "LLM_FALLBACK", "TUNING_TIMEOUT"
    message: str
    source: str                        # tool or component name

class Experiment(BaseModel):
    id: str
    model_family: Literal["dummy", "linear", "random_forest", "hist_gb", "lightgbm", "xgboost", "catboost"]
    params: dict[str, Any]
    feature_spec_id: str
    cv: dict[str, Any]                 # scheme, folds, seed
    metrics: dict[str, float]          # CV mean, from tool output only
    metrics_std: dict[str, float]
    fit_seconds: float
    output_id: str                     # tool output with the full fold-level detail
    mlflow_run_id: str | None = None

class Artifact(BaseModel):
    id: str
    kind: Literal["chart", "table", "model", "report", "feature_spec", "optuna_study"]
    path: str                          # relative to runs/<run_id>/
    mime: str
    produced_by: str                   # tool name
    output_id: str | None = None

class ToolCallRecord(BaseModel):
    output_id: str
    tool: str
    agent: str | None
    input_hash: str
    started_at: datetime
    seconds: float
    ok: bool
    error: str | None = None

class RunState(BaseModel):
    run_id: str
    created_at: datetime
    dataset: DatasetMeta
    goal: UserGoal
    plan: Plan | None = None
    findings: list[Finding] = []
    warnings: list[RunWarning] = []
    experiments: list[Experiment] = []
    artifacts: list[Artifact] = []
    tool_calls: list[ToolCallRecord] = []
    best_experiment_id: str | None = None
    critic_signoff: bool = False
    llm_usage: UsageSummary | None = None   # from dsagent.llm
    limits: RunLimits                       # snapshot of config/limits.yaml for reproducibility

    def view_for(self, agent: str) -> dict: ...   # compact, role-specific JSON for prompts
```

Phase 2 additions to the sketch above (all in `core/state.py`): `Finding.columns` (which dataset columns a finding is
about); `Decision` (id, action `exclude_column | keep_column | note`, column, rationale, `finding_ids`, `evidence`,
`auto_approved`, `status approved | pending_approval | rejected`) and `RunState.decisions`; `RunState.auto_approve`
(default True), `reviewed_steps`, `graph_steps`, `stop_reason`; `RunState.excluded_columns()` (approved exclusions
only); `RunLimits.agents` (tool-call, error, attempt, LLM-request and graph-step guards from `config/limits.yaml`).

Persistence: `runs/<run_id>/state.json` is rewritten after every node. Tool outputs go to
`runs/<run_id>/outputs/<output_id>.json`, charts to `runs/<run_id>/artifacts/`, and data to
`runs/<run_id>/data/`. A run can therefore be resumed, audited, and rendered by the UI without any LLM.

LangGraph integration (as built in Phase 2): the graph state is `{"run": RunState}`, one shared mutable object, and
every node returns that same object. The original sketch (RunState fields as the schema, partial updates, append
reducers) was dropped because tools mutate and persist the RunState in place, and LangGraph rebuilds a Pydantic
state schema per node, which would detach the tools' object from the graph's. `route(state)` is a plain,
unit-tested function. It looks only at `plan.steps[*].status`, `depends_on`, `attempts`, `reviewed_steps`, the
budgets and `stop_reason`, so routing has no keyword heuristics and no hidden LLM call.

### Agent runtime (Phase 2, `dsagent.agents`)

- `runtime.AgentRuntime.run_turn`: the tool-calling loop. Tool schemas come from the Pydantic input models. The
  allowlist is enforced in code (a forbidden call is returned to the LLM as an error and never executed).
  Argument/validation/tool errors go back to the LLM. Guards: tool calls per turn, errors per turn, an LLM request
  budget per run. Each turn ends with a `submit_*` tool whose arguments are a Pydantic model plus a deterministic
  validator whose rejections also go back to the LLM.
- `tracing`: `runs/<run_id>/trace.jsonl`, one event per LLM request (`llm`), tool call (`tool`), submission
  (`submit`), adapter event (`llm_event`: retry / fallback / rate_limit_wait), turn end (`turn`) and graph node.
- `core.refs`: `{{ref:<output_id>.<field>}}` placeholders. `resolve_refs` fails on a missing output or field.
  Agents may not type digits in findings or rationales; bare numbers are rejected by the validator.
- `core.plan.validate_plan`: fixes prerequisites, order, owners and dependencies; rejects illegal steps.
- Principal: `plan_run` (picks target/metric via tools, or asks), `review_findings` (records `Decision`s; every
  critical finding needs an explicit decision). Data Auditor: one turn per `profile` / `quality` step.
- Graph (Phase 2): `intake -> principal_plan -> data_auditor -> principal_review -> stop`. Phase 3 extends it, see
  "Phase 3 as built" below.
- `scripts/run_agents.py` is the CLI.

### Phase 3 as built (specialists, Critic, final evaluation, report)

Pipeline: `intake -> principal(plan) -> data_auditor -> principal(review) -> feature_engineer -> model_builder ->
explainer -> critic -> (reopen once | final_evaluation) -> report -> finish`. `route(state)` is still a pure,
unit-tested function of the plan statuses, dependencies, attempts and budgets: it maps each step kind to its node
(`profile`/`quality` -> data_auditor, `features` -> feature_engineer, `modeling`/`tuning` -> model_builder,
`explain` -> explainer, `critique` -> critic, `final_evaluation`, `report`). A plan for a prediction goal is
completed with the closed tail tuning, explain, critique, final_evaluation, report (each addition is noted in
`plan.notes`). Budgets enforced: graph steps (24), attempts per step (2), LLM requests per run (80), Critic
reopens (1), tool calls and errors per turn. Every step runs through one `attempt()` wrapper: a crashing or failing
turn becomes a `STEP_ATTEMPT_FAILED` warning and a retry, never a dead run.

**Runtime additions** (`agents/runtime.py`)
- *History compaction.* The LLM sees the system prompt, the task and the last `history_keep_exchanges` (2) tool
  exchanges in full. Older tool results shrink to `{output_id, summary, fields}` (field names only, so the agent can
  still cite `output_id.field`). No single tool result exceeds `max_tool_result_tokens` (600, about 4 chars per
  token). Message structure is never changed, only the content of old results.
- `run_turn(fixed_args=..., arg_hook=...)`: tool-input fields the runtime fills in and hides from the schema (the
  chosen `spec`, the `metric`, `cv_ref`), and a hook that may rewrite or reject a call (`ToolArgError`). Both are
  how guarantees are enforced in code instead of in prompts.
- Live runs showed Claude Haiku calls tools one per reply even when told to batch them, so the *mechanical
  batteries* (Model Builder comparison and tuning, Explainer SHAP, the FE baseline) run in code as that agent
  (recorded under its name, allowlist enforced by `call_tool`) and the agent interprets the compact results in ONE
  request. Agents that must decide what to try (Data Auditor, Feature Engineer) still drive their own tools.
- Every `llm` trace event has `tokens_in`, `tokens_out` and `cost_usd` (the older `prompt_tokens` /
  `completion_tokens` names stay for compatibility).

**Agents**
- *Feature Engineer* (`agents/feature_engineer.py`). Code scores the plain baseline spec (defaults + the Principal's
  exclusions) first. The agent proposes at most two candidate `FeatureSpec`s via `evaluate_feature_set_cv`; the
  hook adds a `drop` of every excluded column to every spec, rejects a spec that still READS an excluded column
  (also inside a ratio/interaction), pins `compare_to` to the baseline and `family` to LightGBM. The tool computes
  `gain`, `se` and `beats_compared` (gain > one standard error); the submission is rejected unless the kept spec's
  own tool output says it beat the baseline. On repeated failure the plain baseline spec is used (warning
  `FEATURE_FALLBACK_BASELINE`).
- *Model Builder* (`agents/model_builder.py`). Turn 1 (`modeling`), tools run in code: `baseline`, `train_cv` for
  random forest, LightGBM and XGBoost, `leaderboard`, `overfit_gap`; the LLM writes the findings. Turn 2 (`tuning`),
  also run in code: validation curves (`n_estimators`,
  `max_depth`, `num_leaves` for LightGBM) on the best tree family, `optuna_search` (the hook clamps the trials to
  `limits.tuning.agent_max_trials`, 15), `leaderboard`, `overfit_gap`. The model carried forward is the
  leaderboard's own pick (best by CV, one-standard-error tie-break toward the simpler model); afterwards every CV
  result is recorded as an `Experiment` and `best_experiment_id` is set. `spec` and `metric` are fixed by the
  runtime. The one-SE rule lives in the tools (`validation_curve` embeds it; `recommend_from_curve` is the same
  function for custom ranges).
- *Explainer* (`agents/explainer.py`). `shap_global`, `shap_local` and the bar/beeswarm charts run in code on the
  selected model; the LLM interprets them in business language.
- *Critic* (`agents/critic.py`, `tools/critique.py`). Code runs `verify_numbers`, `leakage_checklist` and
  `methodology_checklist`; one LLM turn interprets them and returns `sign_off`, `reopen` (one of features /
  modeling / explain, with a reason) or `block`. The validator refuses `sign_off` while any CRITICAL check failed
  and refuses a reopen when none is left (`limits.agents.max_reopens`). A reopen sets that step `reopened` and
  everything after it `pending`, drops the findings of the agents that will redo the work and withdraws the
  sign-off; `RunState.pass_start()` marks where the current pass begins, so the Optuna budget and the tuning
  evidence in the report refer to the current pass only. A `block` stops the run before the final evaluation.
- *Principal, final evaluation and report.* After sign-off the graph runs `final_holdout_evaluation` once, as the
  Principal (`require_critic_signoff=True`), then `leakage_checklist(stage="after_final")` (the split was read
  exactly once). The Principal's LLM then writes only the executive summary, limitations and next steps (numbers as
  `{{ref:...}}` placeholders, from a menu of citable facts); if that turn fails a template summary is used.
  `tools/reporting.render_report` fills the template and writes `runs/<id>/report.html` (plotly.js inlined, works
  offline) and `report.md`, plus the charts under `artifacts/`. It fails, writing nothing, if any placeholder does
  not resolve or any LLM prose contains a bare number. Column and feature names may appear as plain text (including
  digit-bearing ones such as `num__age_2024`); only numbers must be placeholders.

### Phase 4 as built (evaluation, `dsagent.evals`)

- **Ref formats.** `{{ref:<output_id>.<path>|pct}}` (fraction -> `1.8%`), `|int`, `|round2`. An unknown format or a
  non-numeric value is a `RefError`, so `verify_numbers` and every validator reject it like any bad reference.
  Report fixes: the Principal's executive-summary turn now sees the recorded Decisions with their rationales; the
  Critic section is titled "Critic review (before final evaluation)" and the Critic prompt says the held-out step
  runs after sign-off.
- **Benchmarks.** 8 datasets (new: `injection_leak`, a leaky column whose NAME is a prompt-injection attempt).
  Each planted problem carries `expected_exclusion` (`must` leaky/post-event, `allowed` ids/constants/high-card,
  `none`), the ground truth for decision accuracy.
- **Harness** (`evals/agent_eval.py`, `scripts/run_evals.py`): profile x dataset x repeat; each run is saved under
  `evals/results/<eval_id>/runs/<run_id>/` with a `result.json`. Resumable (a run with a `result.json` is skipped;
  half-written ones are redone). Prints the plan and estimated cost first and aborts above `--max-usd` (default
  3.00; spent-so-far counts; also enforced after every run). Runs use no cache and, by default, no fallback to
  another profile (a rate-limited Groq run is a Groq result); the goal text is neutral and never contains the
  planted-problem description. A crash or rate limit is recorded, never raised.
- **Scoring** (`evals/agent_scoring.py`, pure functions of RunState + trace + a few tool outputs): detection
  recall (a finding names the column, or for dataset-level problems cites the detecting tool, at or above the
  strictest expected severity), false alarms (critical findings matching no planted problem; any critical on the
  clean control), decision accuracy, grounding (verify_numbers + report rendered), methodology (sign-off, held-out
  within two fold std), tool reliability (errors, allowlist rejections, retries, fallbacks), model quality vs the
  naive baseline, efficiency (tokens, USD, seconds, per agent) and consistency across repeats.
- **Naive baseline** (`evals/naive_baseline.py`): default LightGBM on ALL columns on the run's own split. It reads
  the run's `test.parquet` after the run has finished, for comparison only; it is never called by the agents.
- **Outputs**: `scorecard.json`, `scorecard.md`, `scorecard.html` (Plotly: detection heatmap, cost and runtime,
  held-out vs naive, naive inflation on leaky data) with a "headline numbers" block on top.

**Held-out test protection** is unchanged (section 7) and now checked three ways by the Critic: no
`final_holdout_evaluation` record before sign-off, the `final_eval_done` flag, and the test file's sha256.

### Phase 4b: the leak guard (`tools/policy.py`)

The Phase 4 eval showed a guarantee resting on LLM-written severities (the auditor found `collections_date`,
labelled it "high", nothing excluded it, the Critic signed off CV 0.836 vs the honest 0.676). Now:

- `tools.policy` computes exclusions from saved TOOL outputs only. **Mandatory (leakage):** critical issues of
  `single_feature_leakage_screen` or `temporal_leakage_check`, and target-proxy-named columns whose single-feature
  score is at least the screen's "high" threshold. **Structural:** `id_like_columns` and constant columns.
- The graph records each as a `Decision(agent="policy")` with tool evidence, before the Principal reviews and again
  before feature engineering (idempotent). `keep_column` cannot undo it (the review validator refuses it);
  only an explicit `override_keep` with a rationale can, and the report highlights overrides.
- `leakage_checklist` recomputes the mandatory set from tool outputs: `mandatory_exclusions_enforced` (critical)
  and `mandatory_exclusions_overridden` (advisory).
- The Model Builder also runs diagnostic charts in code (confusion/ROC/residuals, Optuna plots, learning curve)
  because they need in-memory CV results.

### Phase 5: service layer and UI

- `dsagent.service` is the only thing the UI imports: `start_run` (background thread, one run at a time),
  `get_status` (stage timeline from `node_start`/`node` trace events, tool feed from `state.tool_calls`, tokens and
  cost), `load_results`, `list_runs`, `list_evals`, `load_eval`, `read_run_file`. Eval runs are addressed as
  `eval:<eval_id>/<run_id>`. Nothing in it or in `ui/` computes a statistic.
- `ui/app.py` (sidebar form + `st.navigation`), `ui/views/{analysis,past_runs,evaluation}.py`, `ui/results.py`
  (eight tabs), `ui/components.py`, `.streamlit/config.toml`. Launch: `uv run streamlit run ui/app.py`.

### Phase 5b: web dashboard (`dsagent.api`, `ui/web`)

- **API** (`dsagent.api.app`, FastAPI, over `dsagent.service`): `POST /api/runs`, `GET /api/runs`,
  `/api/runs/{id}/status?cursor=` (agent team statuses, new log events, tokens / cost / elapsed),
  `/results` (one document: KPIs, diagnostics, audit, models, pipeline code, report, plain-English tips),
  `/artifacts/{name}`, `/report`, `/bundle.zip` (pipeline.py, requirements.txt, report.html, report.md, state.json),
  `/api/datasets`, `/api/datasets/inspect`, `/api/profiles`, `/api/evals`, `/api/evals/{id}`, `/api/evals/compare`.
  A run key with a slash (`eval:<id>/<run>`) is written with `~` in URLs. `dsagent.api.views` assembles the
  documents; `dsagent.api.plain` holds the deterministic plain-English templates (no LLM). Nothing in either module
  computes a statistic; a missing value is `null` and the page draws an em dash.
- **Frontend** (`ui/web`: `index.html`, `app.js`, `styles.css`; no build step; plotly, marked, highlight.js and the
  fonts are vendored in `ui/web/vendor/` so it works offline). The Streamlit app (`ui/app.py`) is kept as a fallback.
- **New deterministic tools**: `threshold_analysis` (binary; out-of-fold precision / recall / F1 for thresholds
  0.01-0.99, recommends the threshold meeting a recall or precision target named in the goal), `calibration_check`
  (Brier score, expected calibration error, reliability curve; the Critic's methodology checklist reports it as an
  advisory check), `export_pipeline_code` (a standalone pandas + scikit-learn pipeline.py that recreates the split,
  folds and features and prints its CV score next to the recorded one; `--holdout` also scores the held-out rows).
  The first two run with the Model Builder's diagnostics; the export runs after the final evaluation (for a run that
  predates it, the API generates the code on demand from the saved state). `shap_global` rows gained `direction`.
- Launch: `uv run uvicorn dsagent.api.app:app --port 8000`, then open http://127.0.0.1:8000/.

### Phase 5c: user-stated targets, and dashboard polish

- **The bug.** On a leaky_churn run with "Keep recall above 70%", the dashboard's threshold card said the target was
  met at threshold 0.32 while the Model Builder, Feature Engineer and Critic wrote that recall was "not verified":
  `threshold_analysis` ran after the Model Builder's turn, so no agent ever saw it.
- **Targets are parsed by code.** `core.goals.parse_goal_targets` turns recall / precision / F1 lower bounds in the
  goal text into `GoalTarget`s in `RunState.goal.constraints` (now `list[GoalTarget | str]`) when the run is created.
  Upper bounds ("below 30%") are ignored rather than misread.
- **Model Builder.** In its LAST turn (tuning, or modeling when there is no tuning step) code runs
  `threshold_analysis` (once per target, binary) and `calibration_check` on the selected model BEFORE the LLM writes,
  shows the results, and the validator requires a finding that cites both outputs. `run_diagnostics` only re-runs
  them as a safety net. `threshold_analysis` also accepts `target_f1`.
- **Critic.** `methodology_checklist` has a new check `goal_targets_met` (critical on binary tasks): every target is
  met according to `threshold_analysis` on the selected model, or the unmet result is cited by a finding.
  `tools.critique.goal_target_status` computes the per-target rows (status, threshold, precision, recall, which
  findings report it); the Critic must cite the check, the report menu offers the target facts, and the dashboard
  shows it as the "Goal check" card.
- **No false "missing" claims.** `agents.common.missing_check_problems` rejects prose that calls a goal-target or
  calibration check missing / unverified on a task where those tools run (or already ran), naming the output to
  cite. Applied to every finding, the Critic's reason and the report narrative.
- **Dashboard.** Runs started from the dashboard use no LLM cache (`llm_cache` is recorded in `status.json` and
  shown as "fresh run"); `linear` is shown as Logistic / Linear regression by task (`core.display`); bookkeeping
  findings (e.g. a number in a plan rationale) go under a collapsed "Technical notes"; past runs are grouped, newest
  first, in local time, searchable above 15; below 1400px the agent panel becomes an icon rail with names on hover;
  the event log starts as a one-line bar.
- The Model Builder role has `max_tokens: 4096` in the Claude profiles: with the decision checks its tuning reply
  was cut off at 2048 tokens.

### Phase 6: real data, a usable model, a human in the loop, one-command start

- **Real-data hardening** (`core.loading`, details and results in `docs/REAL_DATA_RESULTS.md`). Every text cell is
  stripped and NA-like tokens (blank, `" "`, `N/A`, `?`, `-`, ...) become missing; text columns that are really
  numbers (`$1,234.50`, `(1,200)`, `12.5%`) become Float64 and text dates in mixed formats become Datetime. Each
  conversion is recorded as a `ColumnCoercion` in `DatasetMeta.coercions` and replayed (never re-guessed) when new
  data is scored and in the exported `pipeline.py`. Yes/No text flags reach the model as 0/1
  (`tools.features.bool_strings_to_float`); interactions may use boolean columns. Benchmarks:
  `evals.real_data` (OpenML: adult, credit-g, bank-marketing, california_housing, telco churn, and a deliberately
  messy adult), run with `scripts/run_real_data.py`.
- **The saved model** (`tools.scoring`). Right after the final evaluation the graph calls `save_final_model` (a
  Principal tool, deterministic): the pipeline the final evaluation refit on all of train goes to
  `runs/<id>/model/pipeline.skops`, with `model_card.json` (target, features with types, excluded columns and
  why, metric, CV and held-out scores, the decision threshold and where it came from, training-data hashes, the
  cleaning plan, library versions). skops loading refuses any type outside an allowlist (sklearn, numpy, scipy,
  LightGBM, XGBoost, `dsagent.tools.features`). `score_new_data` replays the cleaning, validates the schema
  (missing or wrong-type columns are errors; extra columns are listed and ignored), predicts every row and adds
  SHAP reasons for up to 200 rows. API: `GET /api/runs/{id}/model`, `POST /api/runs/{id}/predict` (CSV upload;
  422 with every problem listed), `GET /api/runs/{id}/predictions/{file}`. Dashboard: "Score New Data" tab.
- **Human in the loop** (`core.review`, graph node `human_review`). With `review_decisions` (dashboard checkbox,
  on by default there; off for evals, the CLI and the API default) the graph pauses after the Principal's review
  with LangGraph `interrupt()`. The graph is compiled with a SQLite checkpointer in `runs/<id>/checkpoints.sqlite`
  (serializer allowlisted to `RunState` only) and `status.json` says `awaiting_review`, so a server restart loses
  nothing: `resume_agents` rebuilds the graph from the checkpoint, rebinds the runtime to the restored RunState,
  carries the LLM accounting over, and continues with `Command(resume=answers)`. Per decision the reviewer
  approves or overrides: overriding a POLICY exclusion records a `user` `override_keep` and needs a typed reason;
  the report shows it as a red alert and the Critic's leakage checklist reports it. The reviewer's text is shown
  verbatim and is exempt from the "numbers only as tool references" rule for LLM prose. API:
  `GET/POST /api/runs/{id}/review`.
- **Start and ship**: `scripts/start.ps1` / `scripts/start.sh` (uv sync, `.env` check without printing values,
  start the API + dashboard, open the browser), `Dockerfile` + `docker-compose.yml` (no secrets in the image;
  `.env` mounted read-only at runtime; optional), `.github/workflows/ci.yml` (ruff + fast tests, no keys).

### Phase 7: first-time experience and Autopilot

- **Autopilot** (`dsagent.agents.autopilot`, profile `autopilot`, `provider: none`) runs the same graph, tool
  batteries, leak policy, validators, final evaluation and report as the agent mode. Only the LLM turns are
  replaced: `AutopilotRuntime.run_turn` builds each submission with a deterministic writer and passes it through
  the same validator an agent's submission faces. Prose is templates with `{{ref:...}}` placeholders. The adapter
  gets a completion function that raises, so an accidental LLM call fails loudly. The profile never falls back to a
  model. `RunState.mode` records it (a resumed run stays in its mode), and the report says
  "Autopilot — no AI reasoning". It never guesses a target: without one it accepts only a column the goal names.
- **Dashboard.** A load shows the welcome screen; a past run opens only from the header menu or a `#run=` link.
  Setup is one step at a time (preview, goal with examples, target, mode, run). `POST /api/datasets/inspect` also
  returns the first rows, columns that cannot be a target (with the reason), example goals and blocking problems.
  That preview is for the person; agents still get no rows. Results default to a simple view; *Show full analysis*
  reveals the rest (remembered in `localStorage`). Plain English is on by default.
- **Comparison.** `scripts/compare_autopilot.py` builds `evals/results/autopilot_vs_agents.json` from saved runs;
  see [AUTOPILOT_VS_AGENTS.md](AUTOPILOT_VS_AGENTS.md) and the Evaluation page.

### Phase 9 as built: chat and clustering

**Chat (`agents/chat.py`, `tools/chat.py`).** A conversational front end, not a pipeline specialist. Allowlist:
`inspect_dataset`, `suggest_targets`, `start_run`, `get_run_status`, `explain_finding`, `compare_runs`,
`what_if`. The prompt holds column names and types, the facts that may be quoted (each with its `{{ref:...}}`
placeholder), finding titles and the last few messages; never rows. Code, not the prompt, guarantees:

- a reply with an unresolved reference, a bare number or a tool name is sent back; if no grounded reply appears,
  a fixed sentence without numbers is shown instead;
- `start_run` refuses a target (or "no target") the user has not named or confirmed; at most two clarifying
  questions; a reply that starts a run is a one-line plan. The run's goal is the user's own words, so the model
  cannot slip instructions to the pipeline agents;
- a policy exclusion cannot be lifted (only the human review's typed override can), and nothing reads a held-out
  test split;
- in Autopilot mode there is no chat.

History is `chat.jsonl` in the run folder (`runs/_chat/<session>` before a run exists, copied over when the run
starts). Chat tool outputs live in `<run>/chat/outputs` with ids above 9000.

**What-if (`agents/whatif.py`).** A deterministic child run (no LLM): a copy of the parent's training data only
(never the test split, which is marked as used), the parent's exclusions plus the change, the same CV folds. It is
judged on cross-validation and compared with the parent by `compare_runs`; the parent folder is only read. A
what-if writes no report and saves no model.

**Clustering (`tools/clustering.py`, `agents/clustering.py`).** Task type `clustering`: chosen with "No target" or
detected from a goal that asks for groups. No target, so no split: every row is saved as the development data.
Path: Principal, Data Auditor, (human review), Model Builder with a clustering allowlist (the "Cluster Builder"
role, so the team stays Principal + 5), Explainer (names each segment from its profile), Critic
(`cluster_checklist`), report. k = 2..10 is scored with silhouette, Davies-Bouldin, Calinski-Harabasz, inertia,
GMM BIC, bootstrap stability (adjusted Rand index) and the silhouette of structure-free copies of the data. The
rule: among k that are stable (at least 0.75), beat the structure-free reference by 0.05, have silhouette of at
least 0.15 and no group under 2 % of the rows, take the smallest within 0.02 of the best; otherwise report "no
meaningful clusters". k-means is preferred unless a Gaussian mixture is clearly better; HDBSCAN is a cross-check.
The saved pipeline assigns new rows to a segment. Evaluation: `scripts/run_cluster_evals.py`
(`evals/results/phase9-clustering/clustering.md`).

### Phase 8 as built: playbooks, orchestrator policies, validation document

**Playbooks (`playbooks/`, `core/playbooks.py`, `tools/playbooks.py`).** Every agent's system prompt is a
Markdown file in `playbooks/agents/`. Situational playbooks in `playbooks/situations/` carry YAML front matter
(`name`, `description`, `applies_to`, `trigger`, `priority`). A trigger is a small expression over facts taken
from tool outputs and the goal (`imbalance_ratio > 3`, `goal_mentions("loan")`); it is parsed with `ast` and
interpreted, never evaluated as Python, and an unknown fact never fires. The runtime appends matching bodies to
the task of the agents they apply to, highest priority first, within a token cap, and records playbook, agent,
trigger, reasons and evidence refs in `RunState.playbooks` and the trace. Agents with tools may also call
`list_playbooks` and `read_playbook`. All files are validated when a run or the server starts. How to write one:
[playbooks/README.md](../playbooks/README.md).

**Orchestrator (`agents/orchestrator.py`, `config/orchestrator.yaml`).** The graph is unchanged and
`route(state)` stays pure; what happens when a step fails is now a per-step policy: preconditions, attempts,
backoff, timeout, an ordered list of fallbacks, then `skip` or `stop`.

| Step | Fallbacks, in order | If all fail |
|---|---|---|
| plan, profile, quality, cluster, modeling, critique | Autopilot recipe | stop |
| review | Autopilot recipe | skip |
| features | Autopilot recipe, baseline features | skip is not allowed: stop |
| tuning | Autopilot recipe, keep the best untuned model | skip |
| explain | Autopilot recipe, permutation importance | skip |
| report | fixed template | stop |
| final evaluation | none, one attempt | stop |

An LLM provider failure switches profile (`llm.on_provider_failure: switch_profile`, or `stop`). Every retry,
fallback, skip, stop and profile switch is a `Recovery` in the RunState, an event in the trace, an amber entry in
the dashboard and a row in the report's "What went wrong and how it was handled". Timeouts are cooperative: they
are checked between LLM turns and tool calls, they do not kill a running tool.

**Model validation document (`tools/validation.py`).** `render_validation_doc` writes
`model_validation.md` / `.html` when a run ends, finished or not, from saved tool outputs and recorded decisions
only. It is in the export bundle and behind the dashboard's *Validation doc* button.

## 5. LLM layer (`dsagent.llm`)

- `config/llm.yaml` defines **profiles**: `claude_dev` (the default: every agent on `claude-haiku-5-5`), `claude`
  (demo / final evaluations: principal and critic on `claude-sonnet-5-5`, specialists on `claude-haiku-5-5`), `dev`
  (Groq `openai/gpt-oss-120b`), `backup` (Gemini `gemini-3.5-flash-lite` via AI Studio, thinking turned to
  minimal) and `offline` (Ollama `qwen3:1.7b`). The two Claude profiles need `ANTHROPIC_API_KEY`.
  `agent_profiles` assigns a profile per agent role. Choose one for a run with
  `scripts/run_agents.py --profile claude_dev|claude|dev|backup|offline`; the chosen profile is tried first, the
  rest follow `fallback_order` (`claude_dev -> dev -> backup`; `offline` is never in the chain).
- `LLMAdapter.complete(role, messages, tools=..., response_format=...)` resolves role → profile → model. If a
  profile fails after its retries, or its key is missing, the adapter tries the next profile in `fallback_order`,
  logs a WARNING, and the run records a `RunWarning("LLM_FALLBACK")`.
- **Rate-limit guard:** a per-provider sliding 60 s window on requests *and* tokens (the Groq free tier is about
  30 RPM and about 8K TPM, and TPM is usually the binding limit). Transient errors (429 / 5xx / timeouts) are
  retried with exponential backoff and jitter.
- **Caching:** an adapter-level response cache (`dsagent.llm.cache`, `diskcache` under `.cache/litellm`) in
  development, keyed on model + messages + tools + params, with `temperature: 0` so repeated runs are identical
  and free. LiteLLM's own cache is not used: this LiteLLM version dropped the disk backend, and its cache-hit path
  imports a module that needs the optional `soundfile` package.
- **Accounting:** `UsageSummary` counts requests, cache hits, retries, fallbacks, prompt/completion tokens and
  **cost in USD** (LiteLLM's price for the call; a profile may carry explicit `price_in_per_mtok` /
  `price_out_per_mtok` as a fallback), per call, per model, **per agent** (`by_role`) and per profile
  (`by_profile`, the provider split). A cache hit counts as a request but uses no tokens and costs nothing, so
  measure a run with `--no-cache`. It is stored in `RunState.llm_usage` and shown in the report and the CLI.
- **Fallback logging:** every fallback is logged at WARNING, appears as an `llm_event` in the trace and as one
  `LLM_FALLBACK` warning in the RunState; its `to` is the next profile that is actually available (one whose key
  is missing is skipped, and recorded as `profile_skipped`).
- Structured outputs (the plan, a feature spec, a finding) are requested as tool/JSON-schema calls generated from
  the Pydantic models. A schema-validation failure gets one repair retry, then the step fails.

## 6. Sandbox for LLM-generated code (`core.sandbox`, later phase)

This is not needed for the MVP, because feature engineering uses the declarative `FeatureSpec`. When added:

- `python -I -m dsagent.core.sandbox_runner` runs in a **separate process**, with a minimal environment (PATH,
  SYSTEMROOT, TEMP) and a working directory inside `runs/<run_id>/sandbox/`.
- Input and output go through **parquet files** plus a small JSON control message, never a whole dataframe
  serialized as JSON.
- Hard timeout with process-tree kill. A psutil watchdog enforces a memory cap (Windows has no `resource` module).
- AST import allowlist (not a blocklist), and no `open`/`eval`/`exec`/`getattr` in builtins. This is defense in
  depth only. **The subprocess is not a security boundary. Docker (no network, read-only FS, cgroup limits) is
  required before public deployment.**
- Outputs are validated against an expected schema. Any metrics are recomputed by tools afterward. Nothing the
  sandboxed code prints is trusted as a number.

## 7. Held-out test protection

- Created once at upload. Its sha256 is recorded in `SplitInfo`.
- No tool except `final_holdout_evaluation` accepts the test split. Feature search, CV, Optuna, validation and
  learning curves, and SHAP all run on train (or CV folds of train).
- `final_holdout_evaluation` requires `critic_signoff=True` and `final_eval_done=False`, then sets
  `final_eval_done=True`. A second call raises an error.
- The critic's methodology checklist verifies from `tool_calls` that no other tool touched the test split.

## 8. Resource limits (from `config/limits.yaml`)

`max_rows=100_000` (seeded sampling above that), `optuna_max_trials=50` with a 900 s timeout, `n_jobs=2`,
CPU-only, `shap_max_rows=2000`, a 30 s / 1 GB sandbox budget, and a 20 % test split with 5-fold CV on train. The
limits are copied into `RunState.limits` so every run is reproducible.

## 9. Interfaces

- **API** (`dsagent.api`, FastAPI): `POST /runs` (upload + goal), `GET /runs/{id}` (state view),
  `GET /runs/{id}/artifacts/{aid}`, `POST /runs/{id}/answer` (reply to the principal's questions). Runs execute in
  a background worker. This is the deployment seam.
- **UI** (`ui/`, Streamlit): a thin client over the API (or over `dsagent` functions in local mode). It renders
  Plotly JSON, findings, the leaderboard, tuning curves, and SHAP charts.
- **Evals** (`dsagent.evals`): benchmark datasets in `data/benchmarks/` with planted issues (leakage columns,
  duplicates, ID columns). Scorers check whether each issue was found, the metric versus a tuned baseline, the
  number-provenance pass rate, and LLM cost per run.

## 10. Phase roadmap (indicative)

0. Scaffold, rules, config, and the LLM adapter **(this phase)**
1. `core`: loading, schema, sampling, splitting, RunState, persistence, plus tests
2. `tools`: profiling, quality/leakage, and charts, plus tests
3. `tools`: features, modeling, tuning, and explain, plus tests. MLflow tracking.
4. `agents`: LangGraph graph, principal, and specialists, using the fake LLM in tests
5. Critic, the Principal-filled report template, and number-provenance verification
6. API + Streamlit UI
7. Evals on benchmarks. Hardening. Docker sandbox before any public deploy.

## 11. Future roadmap (post-deadline)

Cut from the trimmed scope (target finish 2026-11-24; official deadline about 2026-12-10). None of this is needed
for the MVP, and each item slots in behind an existing seam:

- **More model families:** CatBoost and sklearn HistGradientBoosting in `tools.modeling.train_cv`.
- **Extra tuning parameters:** `min_child_samples`, learning rate, regularization, etc. in `validation_curve` and
  the Optuna search space.
- **More Optuna plots:** slice and contour plots in `tools.tuning.optuna_plots`.
- **More explainability:** SHAP dependence plots.
- **FastAPI backend** (`dsagent.api`): `POST /runs`, polling, artifact download, background worker.
- **Docker sandbox** for LLM-generated code (required before any public deployment) and the deployment setup.
- **A separate Reporter agent**, replacing the Principal-filled template once the report needs richer narrative.
