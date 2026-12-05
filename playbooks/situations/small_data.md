---
name: small_data
description: Fewer than two thousand development rows, so scores are noisy.
applies_to: [principal, feature_engineer, model_builder, critic]
trigger: >-
  n_rows < 2000
priority: 60
---
This is a small dataset.
- Fold-to-fold noise is large: treat a gain smaller than one standard error as no gain.
- Prefer the simpler model and few engineered features; every extra candidate raises the chance of a lucky result.
- Watch the gap between training and validation scores.
- Say in your findings that results are uncertain because of the sample size.
