# M5 factor-sensitivity — self-contained copy for review

This folder is a COPY of the M5 code and results for easy reading. The original
files remain in their normal folders (`configs/`, `src/evaluation/`,
`training/factor_sensitivity/`). Nothing here has been committed yet.

Large files intentionally EXCLUDED: the 9 prediction caches
(`training/factor_sensitivity/results/preds_*.pt`, ~6.6 GB total) are server-only
and not needed to read the results or understand the code.

## Contents
- `phase0_inspection.txt` — Phase 0 read-only findings (checkpoint/test paths, reusable functions, 512x512 / {0,1} check)
- `phase2_run.log` — full evaluation run log (9 train-test pairs)
- `src_evaluation/` — copies of the 4 scripts written for M5:
  - `factor_sensitivity.py` — single-level experiment engine (reuses ConfusionAccumulator for all scoring)
  - `run_factor_sensitivity.py` — Phase 2 driver (3 frozen baselines x 3 test sets, all levels)
  - `factor_reports.py` — aggregates per-pair JSONs into matrices, CSVs and plots
  - `factor_errors.py` — Phase 3 worst-tile FP/FN overlays and contact sheets
- `configs/factor_sensitivity.json` — fixed thresholds and factor levels (resolution 1.0/0.5/0.25, boundary shifts ±2/±5 px x+y, erode/dilate 1/2, tolerant r=2/3, appearance brightness/contrast/saturation)
- `smoke/` — Phase 1 smoke results (3 text findings + 3 raw JSONs; Mass baseline, 40 tiles)
- `phase2/` — 27 per-pair result JSONs (3 experiments x 9 train-test pairs), each with IoU before/after, Δpp, precision/recall after; boundary also has tolerant IoU r2/r3 and excluded-tile counts
- `matrices/` — `resolution_matrix.md`, `boundary_matrix.md`, `appearance_matrix.md` + matching `*_results.csv` + `*_iou_vs_level.png` (one plot per experiment)
- `errors/` — `error_examination.txt` (worst 10 tiles per pair), `error_patterns.txt` (one paragraph per pair from visual inspection), and 9 subfolders `<train>_<test>/` with 10 overlay PNGs each + a contact sheet (green TP, red FP, blue FN)

## Headline measured results (descriptive only, no causal claims)
- Resolution is the most sensitive factor: mean |ΔIoU| 38.9 pp in-domain, 20.7 pp cross-dataset; worst single change 60.5 pp
- Boundaries: mean 8.4 pp in-domain, 3.3 pp cross; Appearance: mean 3.0 pp in-domain, 3.8 pp cross
- No model was retrained; threshold 0.5 throughout; all 9 train-test pairs evaluated
