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
- Read PR AUC and the recall / precision of the rare class next to ROC AUC, and compare with the dummy baseline.
- The default threshold is rarely right here: quote the threshold table when you discuss decisions.
- Check calibration before treating a score as a probability, especially if class weights were used.
