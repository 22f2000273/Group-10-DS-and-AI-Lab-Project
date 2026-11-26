# M5_AGAIN — factor-isolation study (all NEW files for this plan)

Everything for this run lives in this folder; originals in `src/`, `configs/`,
`training/`, and `m5/` were NOT modified. Move these files to their original
folders later if desired.

## Structure
- `factor_exp/` — package: registry, runner, 3 transform modules, metrics_ext, phase scripts 0–4, analyze.py, configs/factors.yaml, tests (12 passed), smoke_factors.sh, README_factors.md
- `smoke/` — toy data + toy checkpoints + reduced-grid smoke outputs (phases 0–4 + analyze) — `smoke/smoke_run.log`, `smoke/results/`, `smoke/figures/`
- `training/factor_isolation/` — REAL outputs:
  - `models.json`, `step0_registry.txt` — 9 final baselines (3 datasets × seeds 42/43/44); cluster counts 2416/25/10 verified
  - `subsets/*.csv` — fixed 500-tile WHU/Inria subsets (seed 0); all 40 Mass tiles
  - `build_smoke.txt` — real pytest + toy-smoke output
  - `phase0_identity.txt` + `matrix_iou_identity.csv` + `matrix_rtd_identity.csv` — 27/27 identity checks vs M4 results.json (max diff 4.7e-9)
  - `phase1_resolution.txt` — rescale/roundtrip sweeps + matched-GSD headlines
  - `phase2_annotation.txt` — shifts/erode/dilate, boundary-tolerant r2/r3, band-tolerant k, equivalent-perturbation references
  - `phase3_appearance.txt` — brightness/contrast/gamma/cast sweeps + matched/self-match headlines
  - `phase4_combined.txt` — 2×2 combined cells, interaction, unexplained residual
  - `phase5_analysis.txt` — bootstrap CIs, seed spread, conclusion summary
  - `tables/*.csv` + `tables/*.md` — all condition rows + final conclusion table
  - `figures/*.png` — IoU-vs-GSD, appearance curves, recovery bars, 2×2 interaction
  - `per_tile/*.npz` — per-tile TP/FP/FN + cluster IDs for paired bootstrap
  - `pred_cache/*.pt` — thresholded prediction caches (server-only working caches, gitignored by *.pt)

## Wording
Recovery under matching; sensitivity to an intervention; unexplained residual.
NOT claims of causation; the residual is not attributed to geography or any one factor.
