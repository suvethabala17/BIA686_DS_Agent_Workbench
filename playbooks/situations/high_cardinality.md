---
name: high_cardinality
description: At least one categorical column has very many levels.
applies_to: [data_auditor, feature_engineer, explainer, critic]
trigger: >-
  n_high_cardinality > 0
priority: 55
---
Some categorical columns have many levels.
- One-hot encoding them explodes the feature count; use in-fold target or frequency encoding.
- Check whether such a column is really an identifier or a near-copy of the target before using it.
- Encodings learned from the target must be fitted inside each fold only.
- Rare and unseen levels will appear in new data; mention it as a limitation if the column matters.
