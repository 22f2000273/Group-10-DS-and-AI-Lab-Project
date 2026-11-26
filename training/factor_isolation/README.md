# Milestone 5 — factor-isolation study

Test-time-only experiments: each baseline model is frozen; only test images
or reference masks are transformed, one factor at a time. The question is how
much of the cross-dataset IoU drop is **recovered when a factor is matched** —
not what causes the drop.

## Folder map

- `phase0_identity.txt`, `matrix_iou_identity.csv`, `matrix_rtd_identity.csv` — identity control: the new runner vs the M4 `results.json` (27 checks, max diff 4.7e-9)
- `phase1_resolution.txt` — rescale / round-trip image sweeps and matched-GSD headlines
- `phase2_annotation.txt` — mask shifts, disk erode/dilate, boundary-tolerant and band-tolerant IoU, equivalent-perturbation references
- `phase3_appearance.txt` — brightness/contrast/gamma/colour-cast sweeps and matched/self-match appearance headlines
- `phase4_combined.txt` — 2×2 combined matching (GSD × appearance) with interaction and unexplained residual
- `phase5_analysis.txt` — bootstrap CIs, seed spread and conclusion summary
- `tables/` — every condition row (long-form CSV) and the markdown tables, including `conclusion_table.csv/md`
- `figures/` — IoU-vs-GSD, annotation/appearance curves, recovery bars, 2×2 interaction chart (captions: sensitivity to an intervention, not proof of cause)
- `per_tile/phase0..4/` — per-tile TP/FP/FN + source-cluster IDs (npz) used by the paired bootstrap
- `subsets/` — fixed 500-tile WHU/Inria subsets (seed 0); all 40 Mass tiles
- `pred_cache/` — thresholded prediction caches (server-only working files, gitignored)
- `smoke/` — toy-data verification of phases 0–4; toy data/checkpoints are server-only

The reusable code for this study is in `../../src/factor_exp/`, fixed settings
in `../../configs/factors.yaml`, and its tests in `../../tests/test_factor_exp.py`.
