# Training records — where to find what

All training and experiment records for Milestones 4–5 live in this folder.

| What you are looking for | Where it is |
|---|---|
| Baseline 3 x 3 transfer matrix (IoU + RTD) | matrices/baseline_seed42/ |
| Equal-budget control (Protocol B, 3,450 steps) | matrices/equal_budget/ |
| Subset-size control (548 tiles) | summaries/subset_control_summary.txt |
| One summary per training run | summaries/ |
| Every main run, its settings and scores | results_tracker.csv |
| Per-run training logs | logs/ |
| ResNet-34 variant, focal-loss comparison, latency | optional/ |
| Hyperparameter tuning after the M4 review (2nd matrix) | hpo/ (see hpo/README.md) |
| Milestone 5 factor-isolation results | factor_isolation/ |
| All figures (training curves, heatmaps, bars) | plots/ |

Checkpoints are not in this repository; they are on the team server (see
../models/README.md).
