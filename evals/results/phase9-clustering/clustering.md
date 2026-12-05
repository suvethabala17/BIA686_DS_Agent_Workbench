# Clustering evaluation (Phase 9)

| Profile | Dataset | True k | Chosen k | ARI | Correct | Critic sign-off | Segments named | Cost (USD) | Seconds |
|---|---|---|---|---|---|---|---|---|---|
| autopilot | segments_four | 4 | 4 | 1.000 | yes | yes | 4 | 0.0000 | 21 |
| autopilot | segments_overlap | 3 | 3 | 0.904 | yes | yes | 3 | 0.0000 | 32 |
| autopilot | uniform_noise | no clusters | no clusters | n/a | yes | yes | 0 | 0.0000 | 32 |
| claude_dev | segments_four | 4 | 4 | 1.000 | yes | yes | 4 | 0.0139 | 99 |
| claude_dev | segments_overlap | 3 | 3 | 0.904 | yes | yes | 3 | 0.0092 | 77 |
| claude_dev | uniform_noise | no clusters | no clusters | n/a | yes | yes | 0 | 0.0093 | 79 |

Correct: 6 of 6. Total cost: $0.0324.

