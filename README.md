# Understanding Cross-Domain Generalization in Semantic Segmentation: A Study Using Aerial Rooftop Imagery

**Group 10 — Data Science and AI Lab (DSAI Labs), IIT Madras BS Degree**
Project guide: Prof. M Nagarajan

## Overview

When a building-segmentation model is trained on aerial images from one dataset and tested on another, its accuracy drops sharply. This project measures that drop and investigates what causes it.

We train one standard model — a plain **U-Net trained from scratch** — separately on three rooftop/building datasets (WHU, Inria, Massachusetts) and test every trained model on all three datasets. Because the model, the training settings and the evaluation are kept identical, any difference in scores can be attributed to the datasets themselves, not to the method.

**Research question:** *To what extent can differences in image resolution, appearance, and annotation boundaries help explain cross-dataset performance degradation in rooftop segmentation, and what limitations remain in attributing the degradation to individual factors?*

The work has three completed parts: **M4** (original common-settings runs), **M4-HPO** (per-dataset tuning by validation IoU, with a second transfer matrix) and **M5** (test-time factor isolation on frozen models).

## Demo (Milestone 6)

**Model checkpoints:** the nine final-model checkpoints (3 datasets × seeds 42/43/44, `.pt` files) are hosted on Hugging Face with the demo: https://huggingface.co/spaces/dutts/dsai-m6-transfer-demo (`models/` folder). Code, training logs and results are in this repository.


The three tuned models can be tried in a Gradio demo: upload an aerial tile (or use a bundled example) and see the predicted rooftop mask from each model — or all three side by side, with a threshold slider. The demo files, including the three model checkpoints, are staged on Hugging Face Spaces: https://huggingface.co/spaces/dutts/dsai-m6-transfer-demo. The Space hosts the demo in static form; the application is in the `app/` folder of this repository (see `app/README.md`).

## Objectives

1. **Measure** the cross-dataset performance drop with a fixed model and a fixed protocol (the 3 × 3 train/test transfer matrix), and investigate how sensitive the scores are to three dataset properties: image resolution, appearance, and annotation boundaries.
2. **(Ambitious)** Attempt to separate and quantify the contribution of each individual factor, while stating clearly what cannot be attributed from the available evidence.

## Datasets

All datasets were prepared in Milestone 2 as 512 × 512 PNG tiles (23,372 tiles in total). Splits were made at the source-image level before tiling, so no source image contributes tiles to two different splits. Labels were standardised to building = 1, background = 0 **without redrawing any label**, and image resolution was deliberately **not** normalised, because resolution is one of the factors under study.

| Dataset | Tiles (train / val / test) | Resolution | Source |
|---|---|---|---|
| WHU (aerial, Christchurch) | 8,188 (4,736 / 1,036 / 2,416) | 0.3 m | https://gpcv.whu.edu.cn/data/building_dataset.html (CC BY 4.0) |
| Inria Aerial Image Labeling | 14,580 (10,530 / 2,025 / 2,025) | 0.3 m | https://project.inria.fr/aerialimagelabeling/ |
| Massachusetts Buildings | 604 (548 / 16 / 40) | 1 m | https://www.cs.toronto.edu/~vmnih/data |

The AIRS dataset is held as a deferred, test-only set and has not been used so far. The datasets themselves are **not** stored in this repository (several GB); they are kept on the team server. Only the preparation code, the tile metadata and the results are maintained here.

## Method

- **Model:** standard U-Net (base width 64; encoder channels 64–128–256–512–1024; two 3 × 3 convolutions with BatchNorm and ReLU per block; 2 × 2 transposed-convolution upsampling with skip connections), **31,037,633 parameters**, trained from scratch. No pre-trained weights in the baseline.
- **Loss:** BCE + Dice. Prediction threshold fixed at 0.5.
- **Frozen protocol (Protocol A):** AdamW (learning rate 1 × 10⁻³, weight decay 1 × 10⁻⁴), cosine schedule, batch size 8, full 512 × 512 tiles, maximum 50 epochs, early stopping with patience 10 on validation IoU, augmentation = flips and 90° rotations (training split only), seed 42. The settings were fixed before the first run and are identical for every run — only the training dataset changes.
- **Metrics:** IoU (primary), precision, recall, F1, accumulated over the full test split. Pixel accuracy is not reported (buildings cover only ~11–19% of pixels, so it would be misleading).
- **Relative Transfer Drop (RTD):** RTD = (in-domain IoU − cross-dataset IoU) / in-domain IoU × 100% — the percentage of its own score that a model loses on another dataset.
- **Controls (Milestone 4):** seed repeats (42/43/44) for stability; an **equal-budget control (Protocol B)** in which WHU and Inria are stopped at exactly 3,450 optimiser steps (the number the Massachusetts baseline completed), separating the effect of training amount; and a **subset-size control** (WHU and Inria trained on random 548-tile subsets, three draws each), separating the effect of dataset size.
- **Supplementary comparisons (kept separate from the main matrix):** a U-Net with an ImageNet pre-trained ResNet-34 encoder (segmentation-models-pytorch), a focal-loss variant (focal γ = 2.0 + Dice), and inference-latency measurements.
- **Per-dataset tuning (M4-HPO):** for each dataset separately, a small search over learning rate (3e-4, 3e-3; baseline 1e-3 reused), weight decay (1e-2) and optimizer (SGD momentum 0.9 at lr 1e-2). The winning configuration per dataset was chosen by **validation IoU only** and retrained with seeds 43 and 44.
- **Factor isolation (M5):** frozen models, test images or reference masks changed one factor at a time; recovery under matching is measured, not causation claimed.
- **Validity rules:** identical settings for every run in a given experiment; model selection on the validation split only, never on test; test splits evaluated once, after training; splits fixed at source-image level.

## Repository structure

```
README.md       project overview, setup, how to run and key results
src/            reusable code (see src/README.md for the full tree)
  data/         dataset loading, data checks, toy-data generator
  models/       U-Net / smp ResNet-34 variant definition (model.py)
  evaluation/   train.py, evaluate.py, metrics.py, make_matrix.py,
                generate_plots.py, generate_combined_plots.py
  factor_exp/   M5 factor-isolation package (test-time only)
configs/        model.yaml, train.yaml, inference.yaml, factors.yaml
tests/          24 pytest tests (including the factor_exp tests)
evidence/       smoke-test evidence (logs, configs, matrices)
training/       ALL experiment records — see training/README.md for the full map:
  README.md             folder tree + explanation of every subfolder
  all_results_tracker.csv   combined master table: 17 M4 + 21 M4-HPO runs
  results_tracker.csv       original 18-run M4 table
  figures/                  combined_* curves at root; m4/ (8 figures),
                            m4hpo/ (2), optional/, factor_isolation/ figures inside there
  logs/                     m4/{seed42,seed43,seed44,equal_budget,subset,probe}/,
                            m4hpo/{lr,weight_decay,sgd,seeds}/, optional/
  summaries/                m4/ (one card per run), m4hpo/ (HPO reports + README),
                            optional/ (FINAL_REPORT, latency, variant/focal summaries)
  matrices/                 m4/ (original IoU+RTD), m4hpo/ (optimised + comparison),
                            optional/ (variant + focal matrices)
  factor_isolation/         M5 study: phase reports, tables/, figures/, smoke/
docs/           milestone reports 1–4, architecture diagram, presentation, manual
notebooks/      EDA, preprocessing, model experiments and evaluation notebooks
app/            deployment interface (to be completed in the deployment phase)
models/         README explaining that checkpoints live on the server, not in git
```

Trained checkpoints (`best.pt`, ~119 MB each) exceed GitHub file limits and are kept on the team server only; every run's exact configuration (`config.json`) and per-epoch record (`log.csv`) are preserved with the run outputs on the server, and all reported numbers are reproduced in `training/`.

## Setup

```bash
# 1. Install a PyTorch build matching your CUDA version first, e.g.
pip install torch --index-url https://download.pytorch.org/whl/cu124

# 2. Install the remaining dependencies
pip install -r requirements.txt
# (segmentation-models-pytorch is needed only for the optional ResNet-34 variant)
```

Expected data layout (read-only; the code never writes into it):

```
<data_root>/WHU/{train,validation,test}/{images,masks}/*.png
<data_root>/Inria/{train,validation,test}/{images,masks}/*.png
<data_root>/Mass/{train,validation,test}/{images,masks}/*.png
```

## How to run

**Smoke test** — proves the full pipeline (data checks → training → evaluation → matrix) end to end:

```bash
bash smoke_test.sh                 # uses built-in toy data
bash smoke_test.sh /path/to/data_root   # or check the real prepared data
```

Current result: `bash smoke_test.sh` reports **ALL PASSED**; `pytest` reports **24 passed**. Earlier versions of the script printed "13 pass, 1 warning, 1 skipped" with 12 tests; the newer numbers include the M4-HPO/M5 additions. Evidence is in `evidence/smoke_test/`.

**One baseline training run** (Milestone 4 protocol):

```bash
python src/evaluation/train.py \
  --data_root /path/to/data_root --train_set whu \
  --out runs/baseline/unet_whu_seed42 \
  --arch unet --seed 42 --epochs 50 --batch_size 8 \
  --lr 1e-3 --optimizer adamw --weight_decay 1e-4 \
  --scheduler cosine --patience 10 --loss bce_dice
```

Useful additional flags: `--max_steps N` (equal-budget control), `--subset_size 548 --subset_seed 1` (subset control), `--loss focal_dice` (focal comparison), `--arch smp_unet --pretrained` (ResNet-34 variant), `--resume` (continue from `last.pt`), `--dry_run` (tiny settings, full flow).

Each run writes `config.json` (all settings and library versions), `log.csv` (per-epoch record), `best.pt` / `last.pt` (checkpoints) and `results.json` (test metrics on all three datasets). The transfer matrices are then built with `src/evaluation/make_matrix.py`.

## Key results

### M4 — original common-settings models (seed 42)

Test IoU (rows: trained on; columns: tested on):

| Train \ Test | WHU | Inria | Massachusetts |
|---|---|---|---|
| WHU | 0.8624 | 0.3677 | 0.3959 |
| Inria | 0.6968 | 0.7169 | 0.3052 |
| Massachusetts | 0.5687 | 0.1995 | 0.6665 |

Relative Transfer Drop: four of the six cross-dataset pairs lose **54–70%** of their in-domain score. The two exceptions are both tested on WHU (Inria → WHU 2.79%, Massachusetts → WHU 14.67%), which suggests WHU is the easiest of the three test sets.

What the controls showed:

- **Training amount is not the explanation.** At an equal budget of 3,450 steps, in-domain IoU fell to 0.8015 (WHU) and 0.6314 (Inria), but the cross-dataset drop remained large (e.g. WHU → Inria 0.2453, a 69.4% drop).
- **Dataset size explains only part of it.** With 548-tile subsets, in-domain IoU fell by ≈ 7.6 points (WHU) and ≈ 13.3 points (Inria); even at equal size *and* equal steps, cross-dataset scores stayed far below in-domain scores.
- **Neither pre-training nor the loss changes the picture.** The ResNet-34 variant stayed within ~1.5 IoU points in-domain and showed the same large transfer drop; the corrected focal loss was tied with the baseline on WHU and Massachusetts and clearly lower on Inria. BCE + Dice therefore remains the default loss.
- **Speed:** the checkpoints need ≈ 7.9 ms per 512 × 512 tile (≈ 126 tiles/second, batch size 1).

### M4-HPO — per-dataset tuning (selected models, seed 42)

Selected by validation IoU, then retrained with seeds 43/44: WHU → AdamW lr 3e-4, wd 1e-4 (best val IoU 0.9014); Inria → SGD lr 1e-2, momentum 0.9, wd 1e-4 (0.7539); Massachusetts → AdamW lr 3e-4, wd 1e-4 (0.6656). These tuned models are the recommended setting for future work; the common-settings runs above remain the controlled comparison.

Test IoU of the selected models:

| Train \ Test | WHU | Inria | Massachusetts |
|---|---|---|---|
| WHU | 0.8783 | 0.4022 | 0.3698 |
| Inria | 0.7313 | 0.7394 | 0.3083 |
| Massachusetts | 0.5670 | 0.1952 | 0.6866 |

In-domain test IoU improved for all three datasets (+1.59 WHU, +2.25 Inria, +2.01 Massachusetts points). Cross-dataset scores did **not** improve: the largest RTD reduction was only −3.15 points (WHU → Inria) and the largest RTD increase was +3.79 points (WHU → Massachusetts). The transfer gap is therefore not explained by the common training settings.

### M5 — factor isolation (frozen models, test-time only)

On the selected tuned models, matching GSD recovered 9–14 points of the Inria → Massachusetts drop (21–32%) and was marked "clear" by the bootstrap rule; matching appearance recovered 3–4 points there, but on Massachusetts → Inria it recovered 15–18 points (31–39%). The self-match placebo moved scores in the wrong direction (down to −15 points), so the matching procedure itself is not inflating scores. Combining both factors still left a large unexplained residual (20–32 points). These are measurements of sensitivity and recovery under matching, not causal attributions. The earlier M4-baseline version of this study is preserved in git tag `m5-original-m4`.

Full records: `training/all_transfer_matrix.csv` (all 48 tried models × 3 test sets, IoU and RTD), `training/all_results_tracker.csv` (all M4 + M4-HPO runs), `training/matrices/m4/`, `training/matrices/m4hpo/`, `training/summaries/m4/subset_control_summary.txt`, `training/summaries/optional/` (variant/focal/latency reports), `training/figures/` (combined curves), and `training/factor_isolation/` (M5 tables, figures and phase reports).

## Progress

| Milestone | Content | Status |
|---|---|---|
| M1 (22 Oct 2026) | Problem formulation and project plan | Complete |
| M2 (29 Oct 2026) | Dataset preparation (23,372 tiles, verified) | Complete |
| M3 (5 Nov 2026) | Model and experiment design; pipeline implemented and smoke-tested | Complete |
| M4 (19 Nov 2026) | Model training: 18 main runs + supplementary comparisons (variant, focal loss, latency) | Complete |
| M4 follow-up (26 Nov 2026) | Per-dataset hyperparameter tuning, seed retraining and second transfer matrix | Complete |
| M5 (26 Nov 2026) | Factor-sensitivity and factor-isolation experiments on frozen models — no retraining | Complete |
| M6 (10 Dec 2026) | Final synthesis and reporting | Planned |

## Team

Group 10: Bhawani Dutt, Jaival, Prakhar Mishra, Atharva Sarbhukan, Abhishek Rawat.

## Licence

Code in this repository is released under the MIT Licence (see `LICENSE`). The datasets remain under their own terms: WHU is CC BY 4.0; Inria and Massachusetts state no named licence and are used for research with citation of their sources.
