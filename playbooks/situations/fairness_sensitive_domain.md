---
name: fairness_sensitive_domain
description: The goal concerns decisions about people (credit, lending, hiring, insurance, housing).
applies_to: [principal, data_auditor, explainer, critic]
trigger: >-
  goal_mentions("credit", "loan", "loans", "lending", "mortgage", "hiring", "hire", "hires", "recruiting", "recruitment", "applicant", "applicants", "insurance", "premium", "premiums", "tenant", "tenants")
priority: 90
---
This goal concerns decisions about people, so fairness and legal use matter.
- Look for columns that are, or may stand in for, protected attributes (age, sex, race, religion, disability, marital status, nationality, postcode, name). Name them in a finding; do not drop them silently.
- Never describe a model as fair or unbiased: no tool in this workbench measures fairness.
- When explaining the model, say if such a column or a likely proxy is among the strongest drivers.
- The report must say that a fairness review by a person is needed before the model informs real decisions.
