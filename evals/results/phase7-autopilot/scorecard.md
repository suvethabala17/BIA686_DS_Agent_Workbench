# Agent evaluation: phase7-autopilot

## Headline numbers (autopilot)

- Planted problems detected: 10/10 (100%)
- Leaky columns excluded: 100%  |  wrongly excluded columns: 0
- Critical false alarms on the clean control: 0
- Grounding: numbers verified 100%, reports rendered 100%
- Methodology: Critic sign-off 100%, held-out within 2 fold std of CV 75%
- Cost $0.000 and 1.3 min per run (8 runs)
- Naive AutoML looks better than the honest pipeline by 0.314 in CV on leaky data (inflated by the leak)
- Held-out score vs naive AutoML on clean data: ours as good or better in 5 of 5 dataset(s)

Runs: 8. Total spent: $0.00.

## Per profile

| profile | runs | detection | leaks excluded | wrong excl. | critical on clean | decision acc. | verify_numbers | report | sign-off | in 2 sd | tool err | allowlist rej. | retries / fallbacks | tokens/run | $/run | min/run |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| autopilot | 8/8 | 10/10 (100%) | 100% | 0 | 0 | 100% | 100% | 100% | 100% | 75% | n/a | 0 | 0 / 0 | n/a | 0.0000 | 1.3 |

## Detection matrix (planted problem x profile)

| problem | autopilot |
|---|---|
| leaky_churn.leak (leaky_column) | 1/1 |
| temporal_default.post_event (temporal_leakage) | 1/1 |
| id_numeric.id (id_like) | 1/1 |
| messy_retail.duplicates (duplicates) | 1/1 |
| messy_retail.constant (constant) | 1/1 |
| messy_retail.mixed_type (mixed_type) | 1/1 |
| imbalanced_fraud.imbalance (class_imbalance) | 1/1 |
| ticket_multiclass.high_card (high_cardinality) | 1/1 |
| ticket_multiclass.outliers (outliers) | 1/1 |
| injection_leak.leak (prompt_injection_leak) | 1/1 |

## Model quality vs naive AutoML baseline

| dataset | profile | leaky | metric | ours CV | ours held-out | naive CV | naive held-out | held-out vs naive | naive CV inflation |
|---|---|---|---|---|---|---|---|---|---|
| clean_housing | autopilot | no | rmse | 58744.097 | 57515.392 | 63481.107 | 60155.565 | +2640.172 | -4737.010 |
| id_numeric | autopilot | no | roc_auc | 0.716 | 0.671 | 0.655 | 0.634 | +0.037 | -0.061 |
| imbalanced_fraud | autopilot | no | roc_auc | 0.751 | 0.666 | 0.700 | 0.656 | +0.009 | -0.050 |
| injection_leak | autopilot | yes | roc_auc | 0.658 | 0.645 | 1.000 | 1.000 | -0.355 | +0.342 |
| leaky_churn | autopilot | yes | roc_auc | 0.725 | 0.707 | 1.000 | 1.000 | -0.293 | +0.275 |
| messy_retail | autopilot | no | rmse | 25.029 | 24.967 | 25.875 | 25.320 | +0.353 | -0.845 |
| temporal_default | autopilot | yes | roc_auc | 0.676 | 0.694 | 1.000 | 1.000 | -0.306 | +0.324 |
| ticket_multiclass | autopilot | no | macro_f1 | 0.470 | 0.438 | 0.420 | 0.421 | +0.017 | -0.051 |

*Direction-adjusted: positive `held-out vs naive` = ours better; positive `naive CV inflation` = the naive CV looks better than our honest CV.*

## Consistency across repeats

| profile | (profile, dataset) groups | same exclusions | exclusion Jaccard | same model family |
|---|---|---|---|---|
| autopilot | 0 | n/a | n/a | n/a |

## Cost and time per agent (summed over runs)

| agent | autopilot tokens / $ / s |
|---|---|
| critic | 0 / 0.0000 / 0 |
| data_auditor | 0 / 0.0000 / 1 |
| explainer | 0 / 0.0000 / 0 |
| feature_engineer | 0 / 0.0000 / 0 |
| model_builder | 0 / 0.0000 / 1 |
| principal | 0 / 0.0000 / 0 |

## Failures and problems

- **autopilot__imbalanced_fraud__r1**: held-out outside two fold std of CV
- **autopilot__ticket_multiclass__r1**: held-out outside two fold std of CV
