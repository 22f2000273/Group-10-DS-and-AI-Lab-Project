# Milestone 5 — factor-isolation study (in plain words)

This study does **not train any model**. We take already-trained rooftop
segmentation models, freeze them, and change only the test pictures or the
reference masks. Each change is made one factor at a time. The question is:
**when we make two datasets more alike, how much of the cross-dataset score
drop comes back?** That is called "recovery under matching". It does not prove
what *caused* the drop.

The models used here are the **selected tuned models (M4-HPO)**:
WHU and Massachusetts use AdamW lr 3e-4, Inria uses SGD lr 1e-2; each has
seeds 42, 43 and 44. Their in-domain test IoUs are 0.8783 / 0.6866 / 0.7394.

The previous version of this study used the original M4 common-settings models.
Those old results are preserved in git under the tag **`m5-original-m4`**;
the files you are reading now show the new tuned-model results.

## What each phase does, in plain words

- **Phase 0 — identity check.** Before changing anything, we check that the
  scoring program gives exactly the same numbers as each model's own saved
  results file. If it does not, we stop. Think of it as calibrating the scale
  before weighing anything.

- **Phase 1 — resolution.** We change how detailed the test image is. Two
  ways: (a) make the buildings smaller or bigger in pixels ("rescale"), and
  (b) keep the same pixel size but blur away detail ("round-trip"). Then we
  try the headline test: make a target dataset's pictures have the same
  ground resolution as the training dataset, and see whether the score
  recovers. Equal-GSD pairs (WHU↔Inria) should change nothing — they are
  control checks.

- **Phase 2 — annotation boundaries.** The model's predictions are stored once
  and never re-run. We only edit the *reference mask*: shift it by 1–10 pixels,
  shrink or grow the buildings, and re-score. We also use two forgiving IoU
  scores: one that dilates both prediction and mask by 2 or 3 pixels, and one
  that ignores a narrow band around building outlines. This asks: how much of
  the gap could just be slightly different labelling conventions?

- **Phase 3 — appearance.** We edit only the test image brightness, contrast,
  gamma and colour cast. Then the headline test: change the test image's
  colour statistics to look like the *training* dataset's statistics (using
  train data only), and see if the score recovers. We also do a placebo:
  match the test image to its *own* statistics; that should improve nothing.
  If the placebo improves a lot, the matching tool itself is suspicious.

- **Phase 4 — combined.** We match resolution and appearance at the same
  time (2×2: neither / resolution / appearance / both). The "interaction"
  tells us whether the two overlap. Whatever is still missing is reported as
  an unexplained residual — not attributed to geography or any one cause.

- **Phase 5 — statistics.** We resample whole source images 1,000 times
  (bootstrap) to put uncertainty bars on the numbers, check how much seeds
  disagree, and write the final tables and figures. Every caption says:
  sensitivity to an intervention, not proof of cause.

## Folder map

- `phase0_identity.txt`, `matrix_iou_identity.csv`, `matrix_rtd_identity.csv` — identity check vs each model's own results.json (27 checks)
- `phase1_resolution.txt` — rescale / round-trip sweeps and matched-GSD headlines
- `phase2_annotation.txt` — shift / erode / dilate, boundary-tolerant and band-tolerant IoU, equivalent-perturbation references
- `phase3_appearance.txt` — brightness/contrast/gamma/colour-cast sweeps and matched/self-match headlines
- `phase4_combined.txt` — 2×2 combined matching with interaction and unexplained residual
- `phase5_analysis.txt` — bootstrap confidence intervals, seed spread, conclusion summary
- `tables/` — every condition row (long-form CSV) and markdown tables, including `conclusion_table.csv/md`
- `figures/` — IoU-vs-GSD, annotation/appearance curves, recovery bars, 2×2 interaction chart
- `per_tile/phase0..4/` — per-tile TP/FP/FN and source-cluster IDs (npz) used by the bootstrap
- `subsets/` — fixed 500-tile WHU/Inria subsets (seed 0); all 40 Mass tiles
- `pred_cache/` — thresholded prediction caches (server-only working files, gitignored)
- `smoke/` — toy-data verification of phases 0–4; toy data/checkpoints are server-only

Code: `../../src/factor_exp/` · fixed settings: `../../configs/factors.yaml` ·
tests: `../../tests/test_factor_exp.py`.
