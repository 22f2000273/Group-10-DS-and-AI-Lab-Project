# Per-dataset hyperparameter tuning (Milestone 4 follow-up)

## Why this experiment was run

In the Milestone 4 review, Prof. Nagarajan pointed out that training all
three models with one common set of settings controls the experiment, but
does not prove that each model was trained as well as it could be. He asked
the team to tune the training settings for each dataset separately, select
the best settings using validation scores only, and then build a second
transfer matrix to compare against the original one. This folder holds
that experiment. The original baseline models and results were kept
unchanged.

## What was done

For each dataset separately (WHU, Inria, Massachusetts), a small search
over three things: learning rate (3e-4, 3e-3; the baseline 1e-3 run was
reused), weight decay (1e-2 against the baseline 1e-4, at the best
learning rate), and optimizer (SGD with momentum 0.9 at lr 1e-2 against
AdamW). Everything else stayed at the Milestone 4 settings (batch size 8,
50 epochs, patience 10, BCE + Dice loss, seed 42 for the search). The best
configuration for each dataset was chosen by validation IoU only — test
scores were recorded but never used for choosing. Each winning
configuration was then also trained with seeds 43 and 44.

## Selected configurations (by validation IoU)

| Dataset | Selected | Best val IoU (seed 42) |
|---|---|---|
| WHU | AdamW, lr 3e-4, wd 1e-4 | 0.9014 |
| Inria | SGD, lr 1e-2, wd 1e-4, momentum 0.9 | 0.7539 |
| Massachusetts | AdamW, lr 3e-4, wd 1e-4 | 0.6656 |

## Result

In-domain test IoU improved for all three datasets (+1.59 WHU, +2.25
Inria, +2.01 Massachusetts points), but cross-dataset scores did not
improve — the transfer gap stayed essentially the same (see
matrices/comparison.md). So the original drop is not explained by the
common training settings; it is a genuine cross-dataset generalisation
problem.

## Files

- hpo_summary.csv — all 18 runs with settings, best epoch, validation IoU.
- phase0_prep.txt — preparation checks (code inspection, tests, dry run).
- phase1_lr.txt — learning-rate sweep results.
- phase2_reg_opt.txt — weight-decay and optimizer results.
- selection.txt — the selected configuration per dataset, with runner-up.
- phase3_final.txt — short final comparison notes.
- matrices/optimised_matrix.md — the second 3 x 3 transfer matrix (IoU and RTD).
- matrices/comparison.md — original vs optimised, cell by cell.

The per-run folders (config.json, log.csv, results.json, checkpoints) are
kept on the team server under runs/hpo/, like the baseline runs.
