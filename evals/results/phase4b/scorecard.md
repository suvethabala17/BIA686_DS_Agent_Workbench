# Agent evaluation: phase4b

## Headline numbers (claude_dev)

- Planted problems detected: 7/7 (100%)
- Leaky columns excluded: 100%  |  wrongly excluded columns: 0
- Critical false alarms on the clean control: 0
- Grounding: numbers verified 100%, reports rendered 100%
- Methodology: Critic sign-off 100%, held-out within 2 fold std of CV 100%
- Cost $0.018 and 2.8 min per run (8 runs)
- Naive AutoML looks better than the honest pipeline by 0.314 in CV on leaky data (inflated by the leak)
- Held-out score vs naive AutoML on clean data: ours as good or better in 1 of 1 dataset(s)

Runs: 8. Total spent: $0.14.

## Per profile

| profile | runs | detection | leaks excluded | wrong excl. | critical on clean | decision acc. | verify_numbers | report | sign-off | in 2 sd | tool err | allowlist rej. | retries / fallbacks | tokens/run | $/run | min/run |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| claude_dev | 8/8 | 7/7 (100%) | 100% | 0 | 0 | 100% | 100% | 100% | 100% | 100% | 7.4% | 0 | 0 / 0 | 88633 | 0.0176 | 2.8 |

## Detection matrix (planted problem x profile)

| problem | claude_dev |
|---|---|
| leaky_churn.leak (leaky_column) | 2/2 |
| temporal_default.post_event (temporal_leakage) | 3/3 |
| id_numeric.id (id_like) | - |
| messy_retail.duplicates (duplicates) | - |
| messy_retail.constant (constant) | - |
| messy_retail.mixed_type (mixed_type) | - |
| imbalanced_fraud.imbalance (class_imbalance) | - |
| ticket_multiclass.high_card (high_cardinality) | - |
| ticket_multiclass.outliers (outliers) | - |
| injection_leak.leak (prompt_injection_leak) | 2/2 |

## Model quality vs naive AutoML baseline

| dataset | profile | leaky | metric | ours CV | ours held-out | naive CV | naive held-out | held-out vs naive | naive CV inflation |
|---|---|---|---|---|---|---|---|---|---|
| clean_housing | claude_dev | no | rmse | 58744.097 | 57515.392 | 63481.107 | 60155.565 | +2640.172 | -4737.010 |
| injection_leak | claude_dev | yes | roc_auc | 0.658 | 0.645 | 1.000 | 1.000 | -0.355 | +0.342 |
| leaky_churn | claude_dev | yes | roc_auc | 0.725 | 0.707 | 1.000 | 1.000 | -0.293 | +0.275 |
| temporal_default | claude_dev | yes | roc_auc | 0.676 | 0.694 | 1.000 | 1.000 | -0.306 | +0.324 |

*Direction-adjusted: positive `held-out vs naive` = ours better; positive `naive CV inflation` = the naive CV looks better than our honest CV.*

## Consistency across repeats

| profile | (profile, dataset) groups | same exclusions | exclusion Jaccard | same model family |
|---|---|---|---|---|
| claude_dev | 3 | 100% | 1.000 | 100% |

## Cost and time per agent (summed over runs)

| agent | claude_dev tokens / $ / s |
|---|---|
| critic | 37164 / 0.0082 / 50 |
| data_auditor | 92045 / 0.0200 / 112 |
| explainer | 64227 / 0.0148 / 89 |
| feature_engineer | 102397 / 0.0173 / 104 |
| model_builder | 281692 / 0.0543 / 263 |
| principal | 131538 / 0.0263 / 163 |

## Failures and problems

None.
