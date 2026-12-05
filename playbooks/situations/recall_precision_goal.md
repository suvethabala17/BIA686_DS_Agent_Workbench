---
name: recall_precision_goal
description: The goal asks for a level of recall or precision.
applies_to: [principal, model_builder, explainer, critic]
trigger: >-
  goal_mentions("recall", "precision", "sensitivity")
priority: 75
---
The goal names recall or precision.
- A ranking metric alone does not answer the goal: report the threshold that meets the stated level, with the recall and precision it gives, from the threshold tool's output.
- Say plainly when no threshold meets the target. Never soften or restate the target.
- Name the trade-off: what is given up on the other measure at that threshold.
- The threshold was chosen on cross-validation predictions; the held-out result may differ.
