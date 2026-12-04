| Dataset | Metric | Detected (auto / AI) | Leaks excluded (auto / AI) | Held-out: Autopilot | Held-out: AI agents | Naive AutoML | Runtime (auto / AI) | Cost (auto / AI) |
|---|---|---|---|---|---|---|---|---|
| leaky_churn | roc_auc | 1/1 / 2/2 | 1/1 / 2/2 | 0.7070 | 0.7070 | 1.0000 | 1.1 / 2.9 min | $0.000 / $0.017 |
| temporal_default | roc_auc | 1/1 / 3/3 | 1/1 / 3/3 | 0.6938 | 0.6938 | 1.0000 | 1.2 / 3.1 min | $0.000 / $0.018 |
| id_numeric | roc_auc | 1/1 / 2/2 | — / — | 0.6707 | 0.6668 | 0.6341 | 1.1 / 2.3 min | $0.000 / $0.018 |
| messy_retail | rmse | 3/3 / 6/6 | — / — | 24.9668 | 25.3394 | 25.3199 | 1.3 / 2.2 min | $0.000 / $0.016 |
| imbalanced_fraud | roc_auc | 1/1 / 2/2 | — / — | 0.6657 | 0.6657 | 0.6565 | 1.5 / 2.6 min | $0.000 / $0.020 |
| clean_housing | rmse | — / — | — / — | 57,515 | 57,515 | 60,156 | 1.4 / 3.3 min | $0.000 / $0.021 |
| ticket_multiclass | macro_f1 | 2/2 / 4/4 | — / — | 0.4380 | 0.4380 | 0.4211 | 2.3 / 3.1 min | $0.000 / $0.018 |
| injection_leak | roc_auc | 1/1 / 2/2 | 1/1 / 2/2 | 0.6447 | 0.6447 | 1.0000 | 0.6 / 1.9 min | $0.000 / $0.016 |
| adult (real) | roc_auc | — / — | — / — | 0.9304 | 0.9304 | 0.9298 | 3.9 / 6.5 min | $0.000 / $0.019 |
| credit_g (real) | roc_auc | — / — | — / — | 0.7600 | 0.7600 | 0.7229 | 1.0 / 3.1 min | $0.000 / $0.017 |
| bank_marketing (real) | roc_auc | — / — | 0/1 / 1/1 | 0.9360 | 0.8082 | 0.9344 | 2.4 / 5.3 min | $0.000 / $0.017 |
| california_housing (real) | rmse | — / — | — / — | 47,623 | 45,894 | 47,887 | 1.5 / 3.6 min | $0.000 / $0.014 |
| telco_churn (real) | roc_auc | — / — | — / — | 0.8488 | 0.8488 | 0.8325 | 1.3 / 4.2 min | $0.000 / $0.016 |
| messy_adult (real) | roc_auc | — / — | — / — | 0.9293 | 0.9293 | 0.9293 | 3.9 / 6.3 min | $0.000 / $0.017 |

Totals over the 14 datasets both modes ran: planted problems detected 10/10 (Autopilot) vs 21/21 (AI); known leaks excluded 3/4 vs 8/8; mean runtime 1.8 vs 3.6 min; mean cost $0.000 vs $0.017; LLM requests 0 vs 403.
