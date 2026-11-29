# Real-data results (Phase 6)

Until Phase 5 the workbench had only been run on synthetic benchmarks with planted problems. Phase 6 ran the full
agent pipeline (profile `claude_dev`: Claude Haiku for every agent, no response cache) on six public tables from
OpenML. It recorded every crash, wrong type and bad decision, fixed each one in the deterministic tools, and
added a regression test for each fix.

Reproduce: `uv run python scripts/run_real_data.py` (fetches into `data/real/`, which is gitignored). Per-run
records are in `evals/results/real/<dataset>.json`; the full runs are under `evals/results/real/runs/` (not
committed).

## Results

| Dataset | Rows × cols | Metric | Model chosen | CV on train (mean ± sd) | **Held-out** | Naive AutoML held-out | Runtime | Cost |
|---|---|---|---|---|---|---|---|---|
| adult (income) | 48,842 × 15 | ROC AUC ↑ | XGBoost | 0.9290 ± 0.0029 | **0.9304** | 0.9298 | 6.5 min | $0.019 |
| credit-g | 1,000 × 21 | ROC AUC ↑ | Logistic regression | 0.7888 ± 0.0208 | **0.7600** | 0.7229 | 3.1 min | $0.017 |
| bank-marketing | 45,211 × 17 | ROC AUC ↑ | XGBoost | 0.7995 ± 0.0074 | **0.8082** | 0.9344 ⚠ leak | 5.3 min | $0.017 |
| california_housing | 20,640 × 10 | RMSE ↓ | LightGBM | 46,285 ± 1,101 | **45,894** | 47,887 | 3.6 min | $0.014 |
| telco churn | 7,043 × 20 | ROC AUC ↑ | XGBoost | 0.8506 ± 0.0095 | **0.8488** | 0.8325 | 4.2 min | $0.016 |
| messy_adult | 48,842 × 17 | ROC AUC ↑ | XGBoost | 0.9282 ± 0.0022 | **0.9293** | 0.9293 | 6.3 min | $0.017 |

**Total: 6 runs, $0.0995, 29 min.** Every run finished. The Critic signed off on every run and reopened no
steps. In every run the held-out score is within two fold standard deviations of CV.

How to read the table:

- **Naive AutoML** is default LightGBM on *every* column, on the same train/held-out split, with no leakage
  handling. It is a post-hoc comparison only; the agents never see it. It was given the same cleaned split, so it
  benefits from the type fixes below for free (on the raw files it would have treated `TotalCharges` and the
  currency columns as text).
- **bank-marketing**: naive looks 0.13 better only because it uses `duration`, the length of the sales call. That
  is known only *after* the call, when the outcome is decided, so it cannot be used to decide whom to call. The
  Principal excluded it on its own reasoning ("call duration is only known after the call ends, so it would leak
  the outcome into a pre-call model"). The statistical leakage screen did **not** flag it: alone it is a strong but
  not near-perfect predictor. Our 0.808 is the honest number for a model used before the call.
- **adult / messy_adult**: the two tables hold the same rows and the same signal; messy_adult only encodes them
  badly. After the fixes, the messy file scores the same as the clean one (0.929 vs 0.930), and both match the
  naive baseline. There is no leak here and little left to gain over default gradient boosting.
- **credit-g**: small and noisy (fold sd 0.021). The leaderboard picked logistic regression by the
  one-standard-error rule, and it beat the naive LightGBM on held-out (0.760 vs 0.723); the naive LightGBM fits
  train perfectly.
- **california_housing / telco**: better than naive on held-out (RMSE 45.9k vs 47.9k; AUC 0.849 vs 0.833).

## What real data broke, and what was fixed

Each item lists the dataset that exposed it, the root cause, the fix in the deterministic layer, and the
regression test (in `tests/core/test_loading_real_data.py` unless noted).

| # | Found on | Symptom | Root cause | Fix | Test |
|---|---|---|---|---|---|
| 1 | telco churn | **Crash.** Every modeling tool raised `InvalidOperationError: conversion from str to f64 failed in column 'Partner'`, so no model could be trained at all. | `Yes`/`No` text columns are correctly typed `boolean`, but `to_model_frame` cast the *text* to float. | `features.bool_strings_to_float`: yes/no, true/false, y/n, 1/0 text → 1/0; anything else → missing. | `test_yes_no_text_flags_reach_the_model_as_numbers`, `test_train_cv_runs_on_yes_no_flags` |
| 2 | telco churn | **Wrong type, silently dropped.** `TotalCharges` (a key feature) was typed `unknown`, and unknown columns are skipped. | It is numbers stored as text, with 11 blank cells. The blanks are the literal text `' '` (quoted), so the column never parsed as numeric. | `core.loading.clean_table`: strip text, NA-like tokens (blank, `" "`, `' '`, `N/A`, `?`, `-`, ...) → missing, then text that is ≥95% numbers → Float64. | `test_telco_total_charges_blank_strings_become_missing_numbers`, `test_quoted_blanks_are_missing_too` |
| 3 | messy_adult | **Wrong types.** `$1,234.00`, `($1,721)`, `12.5%` and `226,802` columns were typed `categorical` and target-encoded as up to 28,523 "levels". | No currency, accounting-negative, percent or thousands-separator parsing. | `parse_number_strings` (`$`/€/£/¥, `(1,200)` → −1200, `12.5%` → 0.125, `1,234` → 1234; a decimal comma is never guessed). Codes with leading zeros (ZIP-like) and id-named unique columns stay text. | `test_parse_number_strings_handles_spreadsheet_formats`, `test_messy_columns_get_their_real_types` |
| 4 | messy_adult | **Wrong type.** A sign-up date written in three formats (`2021-07-31`, `07/31/2021`, `31 Jul 2021`) became a 3,285-level categorical. | Only ISO dates were recognized. | Per-column date-format detection (ISO plus common formats; day-first vs month-first is chosen by which parses more), recorded as a `ColumnCoercion`. | `test_slash_dates_pick_day_first_when_month_first_cannot_parse`, `test_messy_columns_get_their_real_types` |
| 5 | messy_adult, adult | **Bad levels.** `" "`, `""`, `N/A` and `?` counted as real category levels (917 cells in `occupation`). | Only empty cells were missing. | Same NA-token step as #2. `None` stays a real level. | `test_na_tokens_become_missing_and_whitespace_is_stripped` |
| 6 | telco churn, messy_adult | **Exported `pipeline.py` disagreed with the workbench.** The standalone script typed boolean columns as numeric (`pd.to_numeric("Yes")` → NaN), did not parse currency/date text, and under pandas 3 skipped `str`-dtype columns. | The export template had its own, older typing rules. | The template now carries `NA_TOKENS`, the yes/no tokens and the recorded `COERCIONS`, and replays them (`clean_frame`). | `tests/tools/test_export.py::test_messy_text_columns_are_cleaned_the_same_way_in_the_script` (runs the script, CV within 0.005 of the workbench) |
| 7 | bank-marketing | **Wasted agent step.** The Feature Engineer proposed `housing × loan`, and the validator rejected it as "boolean, not numeric". | Booleans reach the model as 0/1, so their product is a legitimate feature. | `interaction` accepts boolean columns. | `test_interaction_of_yes_no_flags_is_allowed_and_trains` |

Each conversion in #2–#5 is recorded in `DatasetMeta.coercions` and shown to the user as a warning
(`COERCED_TEXT_COLUMN`, `NA_TOKENS_AS_MISSING`). It is **replayed, never re-guessed**, when new data is scored
(`clean_new_data`) and in the exported script, so training, scoring and the export always read a column the
same way.

### Checked and found robust (no change needed)

- **High-cardinality text**: a unique free-text column is typed `text` and skipped; a 3,000-level short code is
  target-encoded inside the CV folds; a text id (`CUST-123456`) is typed `id_like` and excluded by the policy
  (messy_adult, `customer_id`).
- **Wide data**: 300 numeric columns. The audit battery and CV ran in 46 s, and the agent's view of the dataset
  is capped at 60 columns (about 4.4k characters). Test: `test_wide_data_keeps_the_agent_view_small`.
- **Columns constant or empty after the split**: all-null, single-level, and a level present in one row only.
  CV runs (the imputer keeps empty features, and unknown levels fall into "infrequent"). Test:
  `test_columns_constant_or_empty_in_train_do_not_break_cv`.

### Decisions worth noting

- **bank-marketing, `duration`**: excluded by the Principal, not by the policy. This is the one place where the
  guarantee rests on the LLM: a *semantic* post-event leak with a moderate single-feature score. With the new
  human review (Phase 6, step 3), a person sees this decision before modeling.
- **messy_adult, `customer_id`**: excluded by the policy as an identifier, before the Principal looked.
- No step was reopened, and no fallback to another LLM profile was needed. In every run the Model Builder's
  validator sent back one or two submissions (for example, findings that did not cite a required tool output),
  and the agent fixed them on the next try. This is the intended behaviour.

### What the fixes did and did not change

The type fixes are about **correctness**, not leaderboard points. On adult-sized data, gradient boosting with
target-encoded currency strings scored about the same in CV as with real numbers (0.930 vs 0.928 in the dry run).
But those numbers then meant nothing as numbers. `$15,024` and `$15,025` were unrelated categories, and any
amount not seen in training fell back to the prior at scoring time. Telco is the exception that matters most: it
could not be modeled at all before fix #1.

## Cost

| | Runs | LLM requests | Tokens | Cost |
|---|---|---|---|---|
| Real-data benchmark (this page) | 6 | 106 | 531k | $0.0995 |

Per run: $0.014–$0.019, 15–20 LLM requests, 3–6.5 minutes on the dev laptop (i5-8265U, `n_jobs=2`). The
runtime is dominated by cross-validation and Optuna on the 45–49k-row tables, not by the LLM.
