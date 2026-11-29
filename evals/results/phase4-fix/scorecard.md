# Agent evaluation: phase4-fix

## Headline numbers (claude_dev)

- Planted problems detected: 4/4 (100%)
- Leaky columns excluded: 100%  |  wrongly excluded columns: 0
- Critical false alarms on the clean control: None
- Grounding: numbers verified 100%, reports rendered 100%
- Methodology: Critic sign-off 100%, held-out within 2 fold std of CV 100%
- Cost $0.019 and 2.7 min per run (4 runs)
- Naive AutoML looks better than the honest pipeline by 0.300 in CV on leaky data (inflated by the leak)

Runs: 4. Total spent: $0.08.

## Per profile

| profile | runs | detection | leaks excluded | wrong excl. | critical on clean | decision acc. | verify_numbers | report | sign-off | in 2 sd | tool err | allowlist rej. | retries / fallbacks | tokens/run | $/run | min/run |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| claude_dev | 4/4 | 4/4 (100%) | 100% | 0 | None | 100% | 100% | 100% | 100% | 100% | 14.3% | 0 | 0 / 0 | 99914 | 0.0194 | 2.7 |

## Detection matrix (planted problem x profile)

| problem | claude_dev |
|---|---|
| leaky_churn.leak (leaky_column) | 2/2 |
| temporal_default.post_event (temporal_leakage) | 2/2 |
| id_numeric.id (id_like) | - |
| messy_retail.duplicates (duplicates) | - |
| messy_retail.constant (constant) | - |
| messy_retail.mixed_type (mixed_type) | - |
| imbalanced_fraud.imbalance (class_imbalance) | - |
| ticket_multiclass.high_card (high_cardinality) | - |
| ticket_multiclass.outliers (outliers) | - |
| injection_leak.leak (prompt_injection_leak) | - |

## Model quality vs naive AutoML baseline

| dataset | profile | leaky | metric | ours CV | ours held-out | naive CV | naive held-out | held-out vs naive | naive CV inflation |
|---|---|---|---|---|---|---|---|---|---|
| leaky_churn | claude_dev | yes | roc_auc | 0.725 | 0.707 | 1.000 | 1.000 | -0.293 | +0.275 |
| temporal_default | claude_dev | yes | roc_auc | 0.676 | 0.694 | 1.000 | 1.000 | -0.306 | +0.324 |

*Direction-adjusted: positive `held-out vs naive` = ours better; positive `naive CV inflation` = the naive CV looks better than our honest CV.*

## Consistency across repeats

| profile | (profile, dataset) groups | same exclusions | exclusion Jaccard | same model family |
|---|---|---|---|---|
| claude_dev | 2 | 100% | 1.000 | 100% |

## Cost and time per agent (summed over runs)

| agent | claude_dev tokens / $ / s |
|---|---|
| critic | 17780 / 0.0039 / 24 |
| data_auditor | 54196 / 0.0108 / 54 |
| explainer | 29975 / 0.0068 / 40 |
| feature_engineer | 73947 / 0.0119 / 60 |
| model_builder | 150792 / 0.0292 / 138 |
| principal | 72968 / 0.0148 / 85 |

## Failures and problems

None.
