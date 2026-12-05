---
name: regression_target
description: The target is a number (regression).
applies_to: [model_builder, explainer, critic]
trigger: >-
  task == regression
priority: 40
---
This is a regression problem.
- Compare errors with the mean-predicting baseline, not with zero.
- A heavily skewed target or a few extreme values can dominate RMSE; look at MAE as well.
- Say errors in the target's own units, quoted from tool outputs.
- Do not describe the model as accurate without saying how large a typical error is.
