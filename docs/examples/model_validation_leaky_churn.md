# Model validation document

## 1. Purpose and goal

|   |   |
|---|---|
| Goal, as stated by the user | Predict churned from the other columns and tell me which columns to trust. |
| Task | binary |
| Target column | churned |
| Primary metric | roc_auc |
| Targets parsed from the goal | none |
| Who did the analysis | AI agents; every number comes from a deterministic tool |
| How the run ended | all runnable steps are done |
| Language models used | anthropic/claude-haiku-5-5 |

## 2. Data source

|   |   |
|---|---|
| File | leaky_churn.csv |
| SHA-256 of the uploaded file | dda80decdf252a6556cd218bf62c8bceea7e1565cb9343bfbd4bed1dbb0f30d8 |
| Rows (original / used) | 4000 / 4000 |
| Columns | 7 |
| Sampled | no |
| Time column | none |
| SHA-256 of the training split | 8be77552145ad5e8ff1a98b004ffe317478ac2024163f02079da53ed458e2bbf |
| SHA-256 of the held-out split | 40f680e27af5bfe0c4b0f59089dba14986ae48e0ab3e00494342f8611d7543ac |

## 3. Data quality issues

Issues of medium severity or above, as reported by the data tools:

| Severity | Issue | Columns | Detail | Evidence |
|---|---|---|---|---|
| critical | single_feature_leakage | churn_risk_score | 'churn_risk_score' alone reaches CV roc_auc = 1.000 (chance 0.50); a single column this predictive is usually leaked or a proxy for the target. | single_feature_leakage_screen-009.issues[0] |
| medium | target_proxy_name | churn_risk_score | Possible proxy: 'churn_risk_score' - name shares the stem 'churned' with the target 'churned'. Verify it is known before the outcome. | target_proxy_names-010.issues[0] |

### Data Auditor's findings

> **[HIGH] churn_risk_score is a near-perfect proxy for the target**  
> churn_risk_score has an eta of 0.9515 and mutual information of 0.6393 with churned, far above every other column. It likely encodes the outcome, so a model trained with it will look better than it can be in use.  
> *F1 | columns: churn_risk_score | evidence: association_with_target-008.rows[column=churn_risk_score].association, association_with_target-008.rows[column=churn_risk_score].mutual_info*

> **[INFO] Target classes are moderately imbalanced**  
> The churned target is split 65.8% zero versus 34.2% one, an imbalance ratio of 1.928. Accuracy alone will be misleading, so use class-aware metrics or weighting.  
> *F2 | columns: churned | evidence: target_distribution-007.imbalance_ratio, target_distribution-007.minority_share*

> **[LOW] region and monthly_charges carry almost no signal**  
> region has a Cramér's V of 0.02473 and monthly_charges an eta of 0.1122 with churned. Both are weak, so they add little to prediction and should not be relied on.  
> *F3 | columns: region, monthly_charges | evidence: association_with_target-008.rows[column=region].association, association_with_target-008.rows[column=monthly_charges].association*

> **[CRITICAL] churn_risk_score alone predicts the churn target almost perfectly**  
> A single-column screen gives churn_risk_score a near-perfect cross-validated ROC AUC, so it is likely leaked or a proxy for the target. Exclude it from any model that predicts churned.  
> *F4 | columns: churn_risk_score | evidence: single_feature_leakage_screen-009.issues[columns=churn_risk_score].metrics.cv_score*

> **[MEDIUM] churn_risk_score name suggests it is derived from the target**  
> Its name shares the stem 'churned' with the target, which suggests it may be computed after the outcome. This needs confirmation that it is known before churn occurs.  
> *F5 | columns: churn_risk_score | evidence: target_proxy_names-010.issues[columns=churn_risk_score].severity*

> **[LOW] churn_risk_score has extreme robust-z outliers**  
> A small share of churn_risk_score values fall beyond the robust-z outlier threshold. Check these values or winsorize them before modelling.  
> *F6 | columns: churn_risk_score | evidence: outliers-015.issues[columns=churn_risk_score].metrics.pct_robust_z*

> **[INFO] Remaining columns show only weak single-feature signal and are usable**  
> tenure_months and contract are the strongest of the other columns but still weak alone, and the other predictors sit near chance. No duplicates, ID-like, constant, or type problems were found in the data.  
> *F7 | columns: tenure_months, contract, support_calls, monthly_charges, region | evidence: single_feature_leakage_screen-009.rows[column=tenure_months].cv_score, single_feature_leakage_screen-009.rows[column=contract].cv_score, duplicates-011.summary, type_inconsistencies-016.summary*

## 4. Excluded columns

| Column | Excluded by | Reason | Evidence |
|---|---|---|---|
| churn_risk_score | policy (code, from tool evidence) | Policy exclusion: single_feature_leakage_screen found this column alone near-perfect (CV score 0.9995), the signature of leakage; excluded from modeling before feature engineering. | single_feature_leakage_screen-009.issues[0].metrics.cv_score |
| churn_risk_score | principal | Outcome proxy with near-perfect single-column AUC. Already excluded by policy; the exclusion stands and it must not be used to predict churned. | association_with_target-008.rows[column=churn_risk_score].association, single_feature_leakage_screen-009.issues[columns=churn_risk_score].metrics.cv_score, target_proxy_names-010.issues[columns=churn_risk_score].severity |

## 5. Playbooks applied

No situational playbook matched this run.

## 6. Methodology

|   |   |
|---|---|
| Held-out split | stratified, 3200 train / 800 test, made once at upload and read only by the final evaluation |
| Cross-validation | stratified_kfold, 5 folds, seed 42, identical folds for every model; preprocessing refit inside each fold |
| Feature set | 63a6dd2b00. Steps: drop(columns=['churn_risk_score']). |
| Models compared | linear, random_forest, xgboost, lightgbm, dummy |
| Tuning budget | 15 search trials allowed; 15 used |
| Selection rule | best cross-validated score, replaced by a simpler model within one standard error of it |
| Selection made | linear has the best CV roc_auc. (leaderboard-030) |

## 7. Performance

### Cross-validation (train) against the held-out test

| Metric | CV mean | CV std | Held-out test |
|---|---|---|---|
| roc_auc | 0.7251 | 0.0129 | 0.7070 |
| pr_auc | 0.5775 | 0.0156 | 0.5443 |
| f1 | 0.4742 | 0.0265 | 0.4515 |
| log_loss | 0.5699 | 0.0067 | 0.5802 |
| accuracy | 0.7084 | 0.0145 | 0.6963 |

Held-out roc_auc: 0.7070 vs CV 0.7251 +/- 0.0129 (difference -0.0181, within two fold standard deviations). (final_holdout_evaluation-046)

### Baseline

roc_auc: dummy 0.5000 +/- 0.0000, linear 0.7251 +/- 0.0129; linear is better than dummy by 0.2251. (baseline-020)

### Calibration

Brier score 0.1932 (no-skill reference 0.2249); expected calibration error 0.0137: well calibrated. (calibration_check-033)

### Decision threshold against the goal

The goal states no recall, precision or F1 target.

At the suggested threshold 0.27: precision 0.463, recall 0.797, F1 0.586 on 3200 out-of-fold rows. (threshold_analysis-032)

## 8. Explainability

Top features by mean |SHAP| on 2000 train rows: tenure_months (33%), contract_month-to-month (21%), support_calls (15%); the top 3 carry 69% of the total. Explaining class '1'. (shap_global-039)

| Feature | Mean \|SHAP\| | Share |
|---|---|---|
| tenure_months | 0.5347 | 32.9% |
| contract_month-to-month | 0.3465 | 21.3% |
| support_calls | 0.2362 | 14.5% |
| monthly_charges | 0.1988 | 12.2% |
| contract_one-year | 0.1311 | 8.1% |
| contract_two-year | 0.1131 | 7.0% |
| region_central | 0.0316 | 1.9% |
| region_west | 0.0116 | 0.7% |
| region_north | 0.0114 | 0.7% |
| region_east | 0.0102 | 0.6% |

> **[INFO] Tenure, contract type and support calls drive most of the churn signal**  
> Tenure_months carries 32.9% of the model's reliance, and the top three columns together carry 68.7%. The remaining columns matter much less, so the model's view of churn is concentrated in a few customer facts.  
> *F19 | evidence: shap_global-039.features[0].share, shap_global-039.top3_share*

> **[MEDIUM] Who churns, in plain words**  
> Customers with shorter tenure, month-to-month contracts, more support calls and higher monthly charges are pushed toward churning, while one-year and two-year contracts push toward staying. This describes what the model relies on, not what causes customers to leave.  
> *F20 | evidence: shap_global-039.features[1].share, shap_global-039.features[2].share, shap_global-039.features[3].share*

> **[HIGH] Check whether tenure and support calls are known before churn**  
> Tenure_months is the strongest signal, and support calls may be logged while a customer is already leaving. Confirm both are measured as of a date before the churn event, otherwise the model is partly reading the outcome and its trust should be lowered.  
> *F21 | evidence: shap_global-039.features[0].feature, shap_global-039.features[2].feature*

> **[LOW] Example: one customer flagged as likely to churn**  
> For one customer in the sample, the model put churn probability at 58.5%, mainly because of long-running signals from tenure, and that customer did churn. Another customer was predicted to stay at a churn probability of 41.5% but did churn, so individual calls near the middle are not reliable.  
> *F22 | evidence: shap_local-040.explanations[1].predicted_probability, shap_local-040.explanations[0].explained_class_probability*

## 9. Critic checklist

*The Critic reviews the work BEFORE the held-out evaluation, which runs after sign-off. Its findings below therefore do not refer to the held-out result.*

Critic sign-off: granted.

### Number verification

|  | Check | Critical | Detail |
|---|---|---|---|
| PASS | Every reference placeholder resolves to a saved tool output | yes | All placeholders in 62 text(s) resolve. |
| PASS | No bare numbers in LLM prose (findings and decisions) | yes | No bare numbers found. |
| PASS | Every evidence reference points at a real tool output field | yes | All 65 evidence reference(s) exist. |
| PASS | The Principal's step rationales contain no bare numbers | no | Clean. |

### Leakage checklist (before final evaluation)

|  | Check | Critical | Detail |
|---|---|---|---|
| PASS | No excluded column appears in the final FeatureSpec | yes | The final spec reads 5 column(s); none of the 1 excluded column(s) (churn_risk_score) is among them. |
| PASS | The target is not a model input | yes | Target 'churned' is not read. |
| PASS | Every experiment used the final FeatureSpec | yes | All 6 experiment(s) used spec 63a6dd2b00. |
| PASS | Columns named in critical leakage findings are excluded | yes | 1 critical leakage finding(s); all their columns are excluded by approved decisions. |
| PASS | Every column the leakage tools flagged as critical is excluded | yes | 1 column(s) are flagged critical by the leakage tools (churn_risk_score); each is excluded or was kept by an explicit override. |
| PASS | The held-out test split was not read before the final evaluation | yes | No final_holdout_evaluation call, the flag is unset and the file hash matches. |

### Leakage checklist (after final evaluation)

|  | Check | Critical | Detail |
|---|---|---|---|
| PASS | No excluded column appears in the final FeatureSpec | yes | The final spec reads 5 column(s); none of the 1 excluded column(s) (churn_risk_score) is among them. |
| PASS | The target is not a model input | yes | Target 'churned' is not read. |
| PASS | Every experiment used the final FeatureSpec | yes | All 6 experiment(s) used spec 63a6dd2b00. |
| PASS | Columns named in critical leakage findings are excluded | yes | 1 critical leakage finding(s); all their columns are excluded by approved decisions. |
| PASS | Every column the leakage tools flagged as critical is excluded | yes | 1 column(s) are flagged critical by the leakage tools (churn_risk_score); each is excluded or was kept by an explicit override. |
| PASS | The held-out test split was read exactly once, by the final evaluation | yes | One final_holdout_evaluation call; the flag is set and the file hash matches. |

### Methodology checklist

|  | Check | Critical | Detail |
|---|---|---|---|
| PASS | The selected model beats the baseline by more than one standard error | yes | linear roc_auc 0.7251 vs dummy 0.5000: margin 0.2251 against one standard error of 0.0058. |
| PASS | Cross-validation ran on the train split only | yes | All 6 experiment(s) were cross-validated on 3200 rows, the train split. |
| PASS | Every model was scored on identical folds | yes | 1 distinct fold layout(s) across 6 experiment(s). |
| PASS | The tuning budget was respected | yes | Optuna ran 15 trial(s) in 1 search(es); the agent budget is 15. |
| PASS | The overfit severity of the selected model is reported | yes | overfit_gap ran on the selected model (overfit_gap-031): severity none. |
| PASS | The metric is valid for the task and used everywhere | yes | roc_auc is a valid binary metric used for every experiment. |
| PASS | The selected model is the simplest within one standard error of the best | yes | Best roc_auc is 0.7251 (linear), one standard error 0.0058; the selected linear scores 0.7251. |
| PASS | The FeatureSpec beat the plain baseline spec by more than one standard error | yes | The final spec is the plain baseline spec (no engineered features kept). |
| PASS | The predicted probabilities are reasonably calibrated | no | calibration_check-033: Brier score 0.1932 (always predicting the class shares scores 0.2249); expected calibration error 0.0137, well calibrated. |

### Critic's findings (before final evaluation)

> **[INFO] Leakage checks clean, including the excluded risk score**  
> The leakage checklist passed all checks, including the target-not-a-feature check and the critical-leakage check. churn_risk_score stays excluded, and the test split was confirmed untouched.  
> *F23 | columns: churn_risk_score, churned | evidence: leakage_checklist-044.summary*

> **[INFO] Methodology sound: CV on train only, baseline beaten, ROC AUC matches the task**  
> The methodology checklist passed, including cross-validation on the training data only, the same folds across experiments, the baseline check, and the metric-matches-task check. Tuning stayed within budget and overfitting was reported.  
> *F24 | evidence: methodology_checklist-045.summary*

> **[LOW] Caveat on the 'which columns to trust' answer**  
> The linear model's coefficients are only a fair guide to trust if the predictors are not strongly correlated with each other. Read the column ranking as association within this model, not as causal drivers of churn.  
> *F25 | evidence: methodology_checklist-045.summary*

## 10. Human approvals and overrides

No human review was requested for this run: the proposed decisions took effect automatically.

## 11. What went wrong and how it was handled

Nothing needed handling: no retries, fallbacks, profile switches or skipped steps.

## 12. Limitations

- No tool in this workbench measures fairness, causal effects or drift over time; a model's drivers are not causes.
- Performance was measured on one held-out split of one file; data from another period or source may behave differently.

### Serious findings raised during the analysis

> **[HIGH] Do not use churn_risk_score: it is a leakage risk**  
> The audit flags churn_risk_score as a near-perfect proxy for the target, and it is excluded from every spec. Trust the remaining columns (tenure, charges, contract, support calls, region) only through the baseline model.  
> *F10 | columns: churn_risk_score | evidence: evaluate_feature_set_cv-019.compared.mean*

> **[HIGH] Check whether tenure and support calls are known before churn**  
> Tenure_months is the strongest signal, and support calls may be logged while a customer is already leaving. Confirm both are measured as of a date before the churn event, otherwise the model is partly reading the outcome and its trust should be lowered.  
> *F21 | evidence: shap_global-039.features[0].feature, shap_global-039.features[2].feature*

## 13. Reproducibility

|   |   |
|---|---|
| Run id | claude-dev--leaky-churn--r1 |
| Random seed | 42 |
| Code that rebuilds the model | export/pipeline.py, export/requirements.txt |
| Saved model | Saved the linear pipeline (5 input columns, 196.7 KB) and its model card; decision threshold 0.27. |
| Tool calls recorded | 50 (inputs and outputs under outputs/) |
| Generated | 2026-12-05 17:39 UTC |

| Software | Version |
|---|---|
| python | 3.13.17 |
| dsagent | 0.1.0 |
| scikit-learn | 1.9.1 |
| lightgbm | 4.7.0 |
| xgboost | 3.4.1 |
| optuna | 5.1.0 |
| shap | 0.54.1 |
| numpy | 2.5.5 |
| polars | 2.1.0 |
