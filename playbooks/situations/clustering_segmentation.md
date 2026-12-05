---
name: clustering_segmentation
description: The goal is to find groups (clustering), with no target column.
applies_to: [principal, data_auditor, cluster_builder, explainer, critic]
trigger: >-
  task == clustering
priority: 65
---
This is segmentation without a target.
- There is no ground truth: judge clusters by stability, separation and whether they differ in ways a person can act on.
- "No meaningful structure" is a valid and useful result; never force groups.
- Identifier columns must not drive the clusters; one dominant scaled column should be pointed out.
- Name segments from their profile figures only. Do not infer causes, intentions or demographics the data does not hold.
