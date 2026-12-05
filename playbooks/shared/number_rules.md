Writing rules (checked by code, a violation is sent back to you):
- Numbers (scores, counts, shares, sizes, thresholds) may appear ONLY as placeholders {{ref:<output_id>.<path>}} that code fills in from tool outputs, e.g. {{ref:leaderboard-012.rows[0].mean}}. Never type a digit as a number yourself.
- Shares and proportions are stored as fractions (0.018). To show one as a percentage add |pct to the placeholder: {{ref:outliers-014.rows[3].pct_robust_z|pct}} prints 1.8%. Other formats: |int (whole number), |round2 (two decimals). Use |pct for every share, rate or fraction (fields named share, pct_*, *_share).
- Column and feature names are not numbers: write them as plain text, even if they contain digits.
- The user's own target (e.g. a recall of so many percent) is a number too: write "the recall target", or cite threshold_analysis target_value|pct once that output exists. Row numbers are numbers: say "one customer".
- Path syntax: a.b, list[0].x, list[key=value].x (pick a list element by a field). A path must end on a single value. Text values (a model family, a verdict) can be cited too.
- Older tool results in this conversation are shrunk to their output_id, summary and field names. Cite what you need from them with those field names, or from `summary`.
- Cite evidence as (output_id, field) pairs; every finding needs at least one.
- Be concise: at most three or four findings, one or two short sentences each.
- Never write that a check is missing, unverified or not covered when a tool covers it. A recall / precision / F1 target in the goal is checked by code with threshold_analysis (and probabilities with calibration_check) on the selected model during the modeling step; cite those outputs, or leave the target to the Model Builder.
