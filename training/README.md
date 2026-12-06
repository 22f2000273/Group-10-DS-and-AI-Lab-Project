# Training records — map of this folder

Everything produced by the experiments is here. Names are by **experiment**:
`m4` = the original common-settings runs (formerly called "baseline"),
`m4hpo` = the per-dataset hyperparameter search and its selected models,
`optional` = ResNet-34 variant / focal-loss / latency checks,
`factor_isolation` = Milestone 5 test-time factor study.

## Tree

```
training/
├── README.md                 ← this map
├── PROGRESS.md               ← original M4 run-by-run status narrative
├── results_tracker.csv       ← original 18 M4 runs (main experiment only)
├── all_results_tracker.csv   ← COMBINED master table: 17 M4 + 18 M4HPO runs
│
├── figures/
│   ├── combined_all_val_iou.png       ← ALL 48 runs: M4 + M4HPO + optional (incl. extra SGD 3e-4)
│   ├── combined_all_train_loss.png    ← ALL runs: training loss
│   ├── combined_all_val_loss.png      ← ALL runs: validation loss (BCE+Dice)
│   ├── combined_optional_val_iou.png  ← variant / focal / fixed-focal curves only
│   ├── combined_m4_all_runs.png       ← M4 seeds/settings val-IoU curves
│   ├── combined_m4hpo_lr.png          ← LR 3e-4 / 3e-3 vs baseline
│   ├── combined_m4hpo_wd_sgd.png      ← weight decay 1e-2 + SGD 1e-2 / 3e-4
│   ├── combined_m4hpo_seeds.png       ← selected config with seeds 42/43/44
│   ├── combined_m4hpo_loss.png        ← train/val loss of selected configs
│   ├── m4/          ← 8 original M4 figures + PLOTS.md (figure index)
│   ├── m4hpo/       ← optimised_heatmap.png, original_vs_optimised.png
│   └── optional/    ← reserved for optional-experiment figures
│
├── logs/
│   ├── m4/
│   │   ├── seed42/       ← 3 baseline run logs (mass/whu/inria)
│   │   ├── seed43/       ← 3 seed-repeat logs
│   │   ├── seed44/       ← 3 seed-repeat logs
│   │   ├── equal_budget/ ← 2 logs (3,450 optimiser steps)
│   │   ├── subset/       ← 6 logs (548-tile subset control)
│   │   └── probe/        ← one-off inference-timing probe (4 text files;
│   │                       weights are on the server in runs/probe/)
│   ├── m4hpo/
│   │   ├── lr/           ← 6 phase-1 runs (log.csv + stdout per run)
│   │   ├── weight_decay/ ← 3 phase-2 runs with wd 1e-2
│   │   ├── sgd/          ← 3 phase-2 runs with SGD lr 1e-2
│   │   └── seeds/        ← 6 phase-3 retrains (seeds 43/44)
│   └── optional/         ← variant/focal/FOCALFIX console logs
│
├── summaries/
│   ├── m4/          ← one .txt per M4 run (18) + subset_control_summary.txt
│   ├── m4hpo/       ← README.md (full HPO story), hpo_summary.csv,
│   │                   phase0_prep.txt, phase1_lr.txt, phase2_reg_opt.txt,
│   │                   selection.txt, phase3_final.txt
│   └── optional/    ← FINAL_REPORT.md, optional_PROGRESS.md, optional_tracker.csv,
│                       latency.md / latency.py, VARIANT/FOCAL/FOCALFIX summaries
│
├── matrices/
│   ├── m4/          ← baseline_seed42/ (original 3x3 IoU+RTD), equal_budget/
│   ├── m4hpo/       ← optimised_matrix.md + comparison.md (+ IoU/RTD CSVs)
│   └── optional/    ← resnet_variant_matrix.*, focal_loss_matrix.*
│
└── factor_isolation/   ← M5 study on the selected tuned models: phase reports,
                          tables/, figures/, per_tile/ npz, subsets/,
                          pred_cache/ (server-only), smoke/ (toy verification);
                          its README explains every phase in plain words;
                          old M4-baseline results: git tag m5-original-m4
```

## How to read it
1. Start with `all_results_tracker.csv` — every run and its settings, best
   validation IoU and steps, M4 and M4HPO together.
2. For curves, use `figures/combined_*` (all settings on one axis) or the
   per-experiment folders for the original individual figures.
3. For any single run, find its `.txt` card in `summaries/{m4,m4hpo,optional}/`
   and its raw log in `logs/{m4,m4hpo,optional}/`.
4. For transfer/generalisation, compare `matrices/m4/` (original) with
   `matrices/m4hpo/` (selected models). RTD = relative test drop from the
   model's own in-domain score.
5. `factor_isolation/` is a separate test-time-only study; its own files
   explain resolution, annotation and appearance matching.

Model checkpoints are not in GitHub; they stay under `runs/` on the server
(see `../models/README.md`). The scripts that make the figures live in
`../src/evaluation/`.
