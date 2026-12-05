---
name: time_ordered_data
description: The data has dates or a declared time column, so order in time matters.
applies_to: [principal, data_auditor, feature_engineer, model_builder, critic]
trigger: >-
  has_time_column or n_datetime_columns > 0
priority: 80
---
The data is ordered in time.
- Ask of every date and event column: was this value known at the moment of prediction? A column filled in after the outcome is leakage, however well it scores.
- Prefer date parts or elapsed time known at prediction time over raw timestamps.
- If the run has a time column, the splits are time-based; say so, and do not compare these scores with random-split scores.
- If dates exist but no time column was declared, state as a limitation that performance on future data was not tested.
