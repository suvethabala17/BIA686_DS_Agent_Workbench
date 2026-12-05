# Playbooks

The instructions the agents follow, as Markdown you can read, diff and review.

```
playbooks/
  agents/       one system prompt per agent (always loaded)
  situations/   guidance added only when a trigger is true for the run
  shared/       text included by several prompts
```

## Agent prompts (`agents/<key>.md`)

Plain Markdown, no front matter. The keys are fixed: `principal`, `data_auditor`, `feature_engineer`,
`model_builder`, `cluster_builder`, `explainer`, `cluster_explainer`, `critic`, `cluster_critic`, `chat`.
A missing file, an extra file or an unknown `<<placeholder>>` stops the program with an error.

| Placeholder | Filled with |
|---|---|
| `<<number_rules>>` | `shared/number_rules.md` |
| `<<max_candidates>>` | the Feature Engineer's candidate limit (set in code, which also enforces it) |
| `<<max_questions>>` | the Chat agent's question limit (set in code, which also enforces it) |

A prompt explains the rules; code enforces them. Changing a sentence here does not lift an allowlist, a
validator or the leakage policy.

## Situational playbooks (`situations/<name>.md`)

```markdown
---
name: imbalanced_data
description: One class is much rarer than the other (imbalance ratio above three to one).
applies_to: [principal, model_builder, explainer, critic]
trigger: >-
  imbalance_ratio > 3
priority: 70
---
The classes are imbalanced.
- Do not judge the model by accuracy: always predicting the common class already scores high.
```

| Field | Required | Meaning |
|---|---|---|
| `name` | yes | lower_snake_case, equal to the file name |
| `description` | yes | one sentence, shown in the dashboard |
| `applies_to` | yes | agents that receive it: `principal`, `data_auditor`, `feature_engineer`, `model_builder`, `cluster_builder`, `explainer`, `critic` |
| `trigger` | yes | when it is loaded (below) |
| `priority` | no (50) | 0-100; higher is added first when the token cap is reached |

No other fields are allowed.

### Triggers

A small expression language, interpreted by code. It is never `eval`-ed and no model decides whether a
playbook applies.

| Fact | Type | Comes from |
|---|---|---|
| `task` | text | `binary`, `multiclass`, `regression` or `clustering` |
| `n_rows` | number | `profile_dataset.n_rows` (the rows the run develops on) |
| `n_columns` | number | `profile_dataset.n_cols` |
| `n_datetime_columns` | number | `profile_dataset.type_counts.datetime` |
| `has_time_column` | true/false | the run's declared time column |
| `imbalance_ratio` | number | `target_distribution.imbalance_ratio` (classification) |
| `n_high_cardinality` | number | `high_cardinality.rows` |

Allowed: `==  !=  <  <=  >  >=`, `in (...)`, `not in (...)`, `and`, `or`, `not`, parentheses, a true/false fact
on its own, and `goal_mentions("word", ...)`, which matches whole words of the goal text, ignoring case (list
`loan` and `loans` if you want both).

```
task in ("binary", "multiclass") and n_rows < 2000
has_time_column or n_datetime_columns > 0
goal_mentions("recall", "precision")
```

A fact that is not known yet (its tool has not run) makes a comparison neither true nor false: the playbook
does not fire, and neither does its negation.

### What happens to a playbook that fires

- Its body is appended to the task of each agent in `applies_to`, highest priority first, up to
  `playbooks.max_tokens_per_agent` in `config/orchestrator.yaml` (about four characters per token). A
  playbook that does not fit is recorded as left out.
- The run records the playbook, the agent, the trigger, what made it true and the tool-output field behind
  it (`state.json`, the trace, the dashboard's Playbooks page and the model validation document).
- In Autopilot mode no model reads it; it is only recorded.
- Agents that use tools can also call the read-only tools `list_playbooks` and `read_playbook`.

### Writing a good one

- Say what to check or avoid, in a few bullet points. Keep it near 100 tokens.
- Do not write numbers an agent might copy: every number in a finding must come from a tool output.
- Guidance only. If something must always hold, it belongs in code (a validator or a policy), not here.

### Check your change

```powershell
uv run python -c "from dsagent.core.playbooks import validate_playbooks; print([b.name for b in validate_playbooks()])"
uv run pytest tests/core/test_playbooks.py
```

Playbooks are validated when a run starts and when the server starts. A bad file is reported with its path
and the problem; it is never skipped.
