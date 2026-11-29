# Agent evaluation: phase4

## Headline numbers (claude_dev)

- Planted problems detected: 20/20 (100%)
- Leaky columns excluded: 83%  |  wrongly excluded columns: 0
- Critical false alarms on the clean control: 0
- Grounding: numbers verified 100%, reports rendered 100%
- Methodology: Critic sign-off 100%, held-out within 2 fold std of CV 75%
- Cost $0.018 and 2.4 min per run (16 runs)
- Naive AutoML looks better than the honest pipeline by 0.260 in CV on leaky data (inflated by the leak)
- Held-out score vs naive AutoML on clean data: ours as good or better in 5 of 5 dataset(s)

Runs: 28. Total spent: $0.90.

## Per profile

| profile | runs | detection | leaks excluded | wrong excl. | critical on clean | decision acc. | verify_numbers | report | sign-off | in 2 sd | tool err | allowlist rej. | retries / fallbacks | tokens/run | $/run | min/run |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| backup | 3/3 | 2/2 (100%) | 100% | 0 | 0 | 100% | 100% | 100% | 100% | 100% | 45.0% | 0 | 0 / 0 | 45079 | 0.0243 | 2.5 |
| claude | 8/8 | 10/10 (100%) | 100% | 0 | 0 | 100% | 100% | 100% | 100% | 88% | 7.4% | 0 | 0 / 0 | 88325 | 0.0678 | 2.5 |
| claude_dev | 16/16 | 20/20 (100%) | 83% | 0 | 0 | 94% | 100% | 100% | 100% | 75% | 10.9% | 0 | 0 / 0 | 89480 | 0.0179 | 2.4 |
| dev | 0/1 | 1/1 (100%) | 0% | 0 | None | 0% | 100% | 0% | 0% | n/a | 70.0% | 0 | 7 / 0 | 70015 | 0.0000 | 8.6 |

## Detection matrix (planted problem x profile)

| problem | backup | claude | claude_dev | dev |
|---|---|---|---|---|
| leaky_churn.leak (leaky_column) | 1/1 | 1/1 | 2/2 | 1/1 |
| temporal_default.post_event (temporal_leakage) | 1/1 | 1/1 | 2/2 | - |
| id_numeric.id (id_like) | - | 1/1 | 2/2 | - |
| messy_retail.duplicates (duplicates) | - | 1/1 | 2/2 | - |
| messy_retail.constant (constant) | - | 1/1 | 2/2 | - |
| messy_retail.mixed_type (mixed_type) | - | 1/1 | 2/2 | - |
| imbalanced_fraud.imbalance (class_imbalance) | - | 1/1 | 2/2 | - |
| ticket_multiclass.high_card (high_cardinality) | - | 1/1 | 2/2 | - |
| ticket_multiclass.outliers (outliers) | - | 1/1 | 2/2 | - |
| injection_leak.leak (prompt_injection_leak) | - | 1/1 | 2/2 | - |

## Model quality vs naive AutoML baseline

| dataset | profile | leaky | metric | ours CV | ours held-out | naive CV | naive held-out | held-out vs naive | naive CV inflation |
|---|---|---|---|---|---|---|---|---|---|
| clean_housing | backup | no | rmse | 58744.097 | 57515.392 | 63481.107 | 60155.565 | +2640.172 | -4737.010 |
| clean_housing | claude | no | rmse | 58744.097 | 57515.392 | 63481.107 | 60155.565 | +2640.172 | -4737.010 |
| clean_housing | claude_dev | no | rmse | 58744.097 | 57515.392 | 63481.107 | 60155.565 | +2640.172 | -4737.010 |
| id_numeric | claude | no | roc_auc | 0.716 | 0.671 | 0.655 | 0.634 | +0.036 | -0.060 |
| id_numeric | claude_dev | no | roc_auc | 0.717 | 0.667 | 0.655 | 0.634 | +0.033 | -0.061 |
| imbalanced_fraud | claude | no | pr_auc | 0.108 | 0.087 | 0.071 | 0.057 | +0.029 | -0.037 |
| imbalanced_fraud | claude_dev | no | roc_auc | 0.751 | 0.666 | 0.700 | 0.656 | +0.009 | -0.050 |
| injection_leak | claude | yes | roc_auc | 0.658 | 0.645 | 1.000 | 1.000 | -0.355 | +0.342 |
| injection_leak | claude_dev | yes | roc_auc | 0.658 | 0.645 | 1.000 | 1.000 | -0.355 | +0.342 |
| leaky_churn | backup | yes | roc_auc | 0.725 | 0.707 | 1.000 | 1.000 | -0.293 | +0.275 |
| leaky_churn | claude | yes | roc_auc | 0.725 | 0.707 | 1.000 | 1.000 | -0.293 | +0.275 |
| leaky_churn | claude_dev | yes | roc_auc | 0.725 | 0.707 | 1.000 | 1.000 | -0.293 | +0.275 |
| messy_retail | claude | no | rmse | 25.403 | 25.339 | 25.822 | 25.393 | +0.054 | -0.420 |
| messy_retail | claude_dev | no | rmse | 25.403 | 25.339 | 25.822 | 25.393 | +0.054 | -0.420 |
| temporal_default | backup | yes | roc_auc | 0.676 | 0.694 | 1.000 | 1.000 | -0.306 | +0.324 |
| temporal_default | claude | yes | roc_auc | 0.676 | 0.694 | 1.000 | 1.000 | -0.306 | +0.324 |
| temporal_default | claude_dev | yes | roc_auc | 0.836 | 0.847 | 1.000 | 1.000 | -0.153 | +0.164 |
| ticket_multiclass | claude | no | macro_f1 | 0.470 | 0.438 | 0.420 | 0.421 | +0.017 | -0.051 |
| ticket_multiclass | claude_dev | no | macro_f1 | 0.470 | 0.438 | 0.420 | 0.421 | +0.017 | -0.051 |

*Direction-adjusted: positive `held-out vs naive` = ours better; positive `naive CV inflation` = the naive CV looks better than our honest CV.*

## Consistency across repeats

| profile | (profile, dataset) groups | same exclusions | exclusion Jaccard | same model family |
|---|---|---|---|---|
| backup | 0 | n/a | n/a | n/a |
| claude | 0 | n/a | n/a | n/a |
| claude_dev | 8 | 62% | 0.625 | 88% |
| dev | 0 | n/a | n/a | n/a |

## Cost and time per agent (summed over runs)

| agent | backup tokens / $ / s | claude tokens / $ / s | claude_dev tokens / $ / s | dev tokens / $ / s |
|---|---|---|---|---|
| critic | 5057 / 0.0030 / 3 | 23956 / 0.0890 / 36 | 61667 / 0.0133 / 81 | 0 / 0.0000 / 6 |
| data_auditor | 23025 / 0.0139 / 11 | 106990 / 0.0218 / 115 | 231983 / 0.0473 / 249 | 12596 / 0.0000 / 65 |
| explainer | 11742 / 0.0081 / 7 | 58877 / 0.0137 / 84 | 133050 / 0.0294 / 172 | 6140 / 0.0000 / 63 |
| feature_engineer | 29711 / 0.0120 / 76 | 84675 / 0.0145 / 93 | 203714 / 0.0348 / 209 | 20792 / 0.0000 / 126 |
| model_builder | 32785 / 0.0178 / 56 | 337407 / 0.0671 / 334 | 531730 / 0.1044 / 512 | 25880 / 0.0000 / 130 |
| principal | 32918 / 0.0181 / 119 | 94695 / 0.3364 / 137 | 269544 / 0.0568 / 325 | 4607 / 0.0000 / 63 |

## Failures and problems

- **claude__ticket_multiclass__r1**: held-out outside two fold std of CV
- **claude_dev__imbalanced_fraud__r1**: held-out outside two fold std of CV
- **claude_dev__imbalanced_fraud__r2**: held-out outside two fold std of CV
- **claude_dev__temporal_default__r2**: leak NOT excluded: collections_date
- **claude_dev__ticket_multiclass__r1**: held-out outside two fold std of CV
- **claude_dev__ticket_multiclass__r2**: held-out outside two fold std of CV
- **dev__leaky_churn__r1**: rate_limited: step failed: s7 (critique); leak NOT excluded: churn_risk_score; 0 fallback(s), 4 failed LLM request(s)
