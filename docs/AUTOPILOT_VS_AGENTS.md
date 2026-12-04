# Autopilot vs AI agents

Autopilot runs the workbench as a fixed, deterministic recipe with **no LLM**: no API key, no cost, nothing sent
anywhere. The AI agents mode (profile `claude_dev`, Claude Haiku for every agent) runs the same tools on the same
data, with language-model agents making the judgement calls. This page compares them on the 8 synthetic benchmarks
(which have planted problems with known answers) and the 6 real datasets.

Reproduce the Autopilot side for free:

```powershell
uv run python scripts/run_evals.py --profiles autopilot --datasets all --eval-id phase7-autopilot
uv run python scripts/run_real_data.py --profile autopilot
uv run python scripts/compare_autopilot.py
```

The AI numbers come from earlier runs (`phase4b`, `phase4` and the Phase 6 real-data benchmark).
They were not re-run. Synthetic AI rows average the repeats of the newest eval that ran that dataset.

## Results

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

"Held-out" is the one-time score on data the run never saw (ROC AUC and macro F1: higher is better; RMSE: lower is
better). "Naive AutoML" is default LightGBM on every column with no leakage handling.

## What the numbers say

**On most tables the agents did not change the score.** On 10 of the 14 datasets the held-out score is the same to
four decimal places. Both modes use the same tools, the same code-enforced leak guard, the same model families and
the same seeds, and on these tables the agents arrived at the same model.

**Measurable leaks do not need an LLM.** All three planted must-exclude leaks (a copy of the target, a post-event
date, and a leak whose column name tells an AI to keep it) were excluded by code in Autopilot. Nothing was wrongly
excluded on the synthetic sets, and there was no critical false alarm on the clean control. Autopilot cannot be
talked into anything: it never reads a column name as an instruction.

Read the detection column with care. Autopilot's findings are the tools' own messages, so 10/10 measures the
detectors, not judgement. It shows that the planted problems in these benchmarks are ones that statistics can find.

## Where the agents add value

**Knowing *when* a fact becomes known: bank-marketing `duration`.** This is the clearest difference. `duration` is
the length of the sales call. It is only known after the call, so a model that decides whom to call cannot use it.
Alone it is a strong but not near-perfect predictor, so no statistical screen flags it. The AI Principal excluded it
because of what the name means. Autopilot kept it:

| | Held-out ROC AUC | Top driver |
|---|---|---|
| Autopilot (uses `duration`) | 0.936 | `duration`, 32% of the influence |
| AI agents (excluded it) | 0.808 | `contact_unknown`, 14% |

Autopilot's score looks better and is wrong for the real use. Its run signed off, its held-out score agreed with
cross-validation, and nothing in the numbers gave it away. A person can catch it: leave *"Let me check which columns
get excluded"* ticked and exclude `duration` at the review step, or ask of every top driver "would I know this at the
moment of prediction?".

**Inventing inputs: california_housing.** The AI Feature Engineer proposed a feature set that beat the plain columns
by more than one standard error in cross-validation (RMSE 46,285 vs 47,641), and it held up on the held-out data
(45,894 vs 47,623). Autopilot uses the columns as they are.

**Reading the goal and the data in words.** The agents write findings and limitations specific to the table. On
california_housing they noticed in the profile numbers that the target looks capped at a ceiling, although no tool
raised it as an issue, and put that in the limitations. Autopilot's report does not mention it. Autopilot's prose is a template with the
tool numbers filled in. It can also pick a target from a vaguely worded goal, or ask a useful question; Autopilot only
accepts a target you choose or a column your goal names.

## Where they do not

- **Leaks that tools can measure**, identifiers and constant columns: handled by code in both modes.
- **Model choice and tuning**: the leaderboard, the one-standard-error rule and Optuna are code. Both modes picked
  the same model family on 13 of the 14 datasets. The exception is bank-marketing, where the inputs differed.
- **Small score differences**: on id_numeric (0.671 vs 0.667) and messy_retail (RMSE 24.97 vs 25.34) Autopilot is
  slightly ahead, but both gaps are smaller than the fold-to-fold spread. Neither is evidence that either mode is better.
- **Honesty of the estimate**: on imbalanced_fraud and ticket_multiclass the held-out score fell more than two fold
  standard deviations from CV in both modes. That is a property of those tables, not of who ran them.
- **Reliability**: an LLM can miss. In the first synthetic eval (`phase4`, before the code-enforced leak guard) one
  temporal_default run kept the post-event date and reported a near-perfect 0.9999. That is why the guard is code now.

## Cost and time

Autopilot made 0 LLM requests and cost $0. It took about half the time (mean 1.8 vs 3.6 minutes on the dev laptop,
i5-8265U, `n_jobs=2`). The AI runs cost about 1.7 cents each. Autopilot also skips feature search, which is part of
why it is faster. Runtimes were measured on different days, so treat them as rough.

## Which to use

- Use **Autopilot** to try the workbench, to get a baseline, to work offline, or when the data cannot leave the
  machine. Review the top drivers yourself.
- Use **AI agents** when column *meaning* matters (anything recorded during or after the event you predict), when
  engineered inputs could help, or when you want the write-up to speak about your data. It still needs your review:
  the agents' judgement is not guaranteed.

## Limits of this comparison

One run per dataset for Autopilot (it is deterministic), 1 to 3 for the agents, and one agent model (Claude Haiku).
`duration` is the only real-data leak known to need judgement, so "agents catch semantic leaks" rests on one example.
