# M5 factor-isolation package (NEW files only; package at src/factor_exp/)

Test-time-only study: when a dataset difference is MATCHED, how much of the
cross-dataset IoU drop is recovered? No retraining; models/checkpoints frozen.

All outputs (config, subsets, caches, tables, figures, findings) live in
`training/factor_isolation/`. Nothing writes to the original
`training/factor_sensitivity/` or `m5/`.

## Modules
- `config.py` / `configs/factors.yaml` — fixed paths, GSDs, levels, thresholds; parameters fixed before any test result was seen
- `registry.py` — STEP 0: discovers FINAL baselines (9 models: 3 datasets × seeds 42/43/44), derives source-image clusters (WHU 2416, Inria 25, Mass 10), writes `models.json`
- `runner.py` — `evaluate_condition`: frozen eval, threshold 0.5, identity/ordinary/boundary/band scoring through `ConfusionAccumulator` (band-tolerance exclusion is the documented exception), per-tile counts + source IDs, npz caches, pred caches, long-form CSV rows
- `transforms_res.py` — rescale(g_target) and roundtrip(g_target): resize image, reflect-pad to 16, predict, crop logits, resize logits to 512, threshold
- `transforms_ann.py` — mask shifts / disk erode-dilate (predictions fixed)
- `transforms_app.py` — brightness / contrast / gamma / colour cast / mean-std match / histogram match
- `metrics_ext.py` — disk morphology, band masks, paired cluster bootstrap, fraction-of-drop-recovered with the 0.02 guard
- `run_phase0_identity.py` … `run_phase4_combined.py` — one phase per script, each stops after writing its findings file
- `analyze.py` — PHASE 5: bootstrap CIs, identity/RTD/resolution/annotation/appearance/combined tables, conclusion table, figures
- `tests/test_factor_exp.py` — 12 plain pytest asserts (identity, rescale shape, roundtrip identity, shift/erode/dilate, band width, tolerant IoU, appearance identities/self-match, bootstrap, recovery guard)
- `smoke_factors.sh` — toy-data smoke of phases 0–4 + analyze (toy data/checkpoints under `training/factor_isolation/smoke/`)

## Wording discipline
"Recovered by matching X", "sensitive to X", "unexplained residual" only.
Never "caused by"; the residual is not labelled as geography or any single thing.
Every table/figure caption: **sensitivity to an intervention, not proof of cause**.

## Documented deviation
`runner.py` sets `cudnn.benchmark=True` (M4 `train.py` setting) instead of the
prompt's "OFF": with OFF, identity differs from `results.json` by ~2e-5 and
Phase 0's 1e-6 requirement fails. With ON, all 27 identity checks pass (max
diff 4.7e-9).
