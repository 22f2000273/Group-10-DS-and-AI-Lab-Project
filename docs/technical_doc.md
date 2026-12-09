# Technical Documentation

Group 10 — Cross-dataset rooftop segmentation transfer study.
This document covers environment setup, the data pipeline, the model, training and evaluation summaries, inference, deployment, system design, error handling, and reproducibility. Paths are repository-relative unless stated otherwise.

---

## 1. Environment Setup

### 1.1 Requirements

- **Operating system:** any OS that runs Python and PyTorch (the project was developed and run on a Linux team server).
- **Python:** Python 3 (the recorded run logs show Python 3.14 on the team server; any recent Python 3 with a compatible PyTorch build works).
- **Hardware:** the experiments were run under limited compute. Training one baseline model took from ~20 minutes (Massachusetts) to ~5.6 hours (Inria); test-time experiments need far less. A CUDA-capable GPU is strongly recommended for training; evaluation of a single tile takes ~8 ms on the measured setup (Section 6.3).
- **Storage:** the prepared datasets are several GB and are **not** stored in the repository (Section 2.3).

### 1.2 Dependencies

The code imports the following packages:

| Package | Used for |
|---|---|
| `torch`, `torchvision` | Model definition, training, inference |
| `numpy` | Array handling throughout, result files (`.npz`) |
| `pandas` | Tables, metadata, result CSVs |
| `pillow` | Image loading and saving |
| `matplotlib` | Figures (`factor_exp/analyze.py`, plotting scripts, extra tests) |
| `scipy` | Morphological operations in the annotation experiments (`factor_exp/metrics_ext.py`) |
| `pytest` | Test suite in `tests/` |
| `segmentation-models-pytorch` | Optional — only for the supplementary ResNet-34 encoder variant (`--arch smp_unet`) |

> **TODO (known gap):** the repository's `requirements.txt` currently lists `torch, torchvision, numpy, pillow, pandas, pytest, segmentation-models-pytorch`. An earlier version of this document flagged that `matplotlib` and `scipy` were missing from it; both have since been added, so the file is complete for the code in this repository.

### 1.3 Install

```bash
git clone <repository-url>
cd Group-10-DS-and-AI-Lab-Project

python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate

# Install the PyTorch build matching your CUDA version first, e.g.:
pip install torch --index-url https://download.pytorch.org/whl/cu124
pip install -r requirements.txt
```

No API keys, tokens, or environment-variable secrets are required by any part of this project. The only machine-specific setting is the data root path, which is passed as a command-line argument / config value (see `configs/`), never hard-coded in the pipeline code.

---

## 2. Data Pipeline

### 2.1 Dataset sources

| Dataset | Content | Resolution (GSD) | Source | Licence |
|---|---|---|---|---|
| WHU (aerial) | Christchurch, New Zealand | 0.3 m/px | https://gpcv.whu.edu.cn/data/building_dataset.html | CC BY 4.0 |
| Inria Aerial Image Labeling | Five cities (Europe and USA) | 0.3 m/px | https://project.inria.fr/aerialimagelabeling/ | No named licence; test-split labels are withheld by the organisers |
| Massachusetts Buildings | Boston, USA | 1 m/px | https://www.cs.toronto.edu/~vmnih/data | No licence stated; labels are building footprints derived from OpenStreetMap data |

The AIRS dataset is held as a deferred, test-only set and has not been used in any reported result.

### 2.2 Preparation (Milestone 2)

Preparation code: `src/data/check_data.py` (integrity checks) and `src/data/dataset.py` (tile dataset used by all later stages).

Steps:

1. **Split before tiling.** Each dataset was split into train / validation / test at the *source-image* level, so no source image contributes tiles to two different splits.
2. **Tiling.** Images and masks were cut into 512 × 512 PNG tiles.
3. **Label standardisation.** Labels were mapped to building = 1, background = 0. Labels were **not** redrawn or corrected — annotation style is one of the factors under study.
4. **Resolution deliberately not normalised.** WHU and Inria stay at 0.3 m/px and Massachusetts at 1 m/px, because resolution is one of the factors under study.
5. **Metadata.** `metadata.csv` records every tile and, for test tiles, the source image it came from (`source_id`). The M5 bootstrap analysis groups tiles by this source image (cluster).

Prepared tile counts:

| Dataset | Train | Validation | Test | Total |
|---|---|---|---|---|
| WHU | 4,736 | 1,036 | 2,416 | 8,188 |
| Inria | 10,530 | 2,025 | 2,025 | 14,580 |
| Massachusetts | 548 | 16 | 40 | 604 |
| **Total** | | | | **23,372** |

Notes that matter for interpreting results: the Massachusetts test set has only 40 tiles from 10 source images, so its scores and confidence intervals are the least certain. Inria test tiles come from 25 source images; every WHU test tile is its own source image (2,416 clusters).

### 2.3 Where the data lives

The datasets themselves are kept on the team server, not in this repository. To reproduce the experiments, download each dataset from its source above, prepare it with the Milestone 2 code, and point the configs / command-line arguments at the prepared folder. Checkpoints are likewise kept on the team server (Section 10).

---

## 3. Model Architecture

One model is used throughout: a standard **U-Net trained from scratch** (no pre-trained weights in any main result).

- **Definition:** `src/models/model.py` (`build_model`).
- **Size:** 31,037,633 parameters; a saved checkpoint (`best.pt`) is ~119 MB.
- **Structure:** base width 64; encoder channels 64–128–256–512–1024; each block is two 3 × 3 convolutions, each followed by BatchNorm and ReLU; downsampling by max-pooling; upsampling by 2 × 2 transposed convolutions with skip connections from the encoder.

```
Input tile 512 × 512 × 3
   │
   ▼
Encoder:  [Conv-BN-ReLU ×2] → pool → [×2] → pool → [×2] → pool → [×2] → pool → [×2]
          64                128               256               512              1024
   │                                                                            │
   └────────────── skip connections (feature maps copied across) ──────────────┘
                                                                                ▼
Decoder:  up-conv → concat skip → [Conv-BN-ReLU ×2] → … → 512 × 512 × 1 logits
   │
   ▼
Sigmoid → threshold 0.5 → binary rooftop mask
```

- **Output:** one probability per pixel; pixels above the decision threshold (0.5 everywhere in the main results) are predicted building.
- **Supplementary variant (not part of the main results):** a U-Net with an ImageNet pre-trained ResNet-34 encoder (`segmentation-models-pytorch`) was trained as a comparison in Milestone 4 and is reported separately.

Because every block contains BatchNorm, the model carries per-layer running mean/variance statistics from its training data. This is what the AdaBN extra test (Section 5.4) recalibrates.

---

## 4. Training Summary (Milestone 4)

Full record: Milestone 4 report and `training/summaries/`, `training/logs/`, `training/matrices/` in the repository.

### 4.1 Common settings (all main runs)

| Setting | Value |
|---|---|
| Loss | BCE + Dice |
| Input | Full 512 × 512 tiles |
| Batch size | 8 |
| Maximum epochs | 50 |
| Early stopping | Patience 10 epochs on validation IoU |
| Checkpoint selection | Best validation IoU epoch (`best.pt`) |
| Augmentation (training split only) | Horizontal/vertical flips and 90° rotations |
| Decision threshold | 0.5 |
| Seeds | 42 (main), 43 and 44 (repeats) |
| Schedule | Cosine (per epoch) |

Training entry point: `src/evaluation/train.py`. Model selection always uses the **validation** split, never the test split.

### 4.2 Protocol A — the original baseline

All three datasets trained with identical settings: AdamW, learning rate 1 × 10⁻³, weight decay 1 × 10⁻⁴. Keeping the settings identical was the control: any score difference could then be attributed to the data.

Training time (seed 42): Massachusetts ≈ 20 min (best epoch 43, validation IoU 0.6569); WHU ≈ 2.7 h (epoch 39, 0.8851); Inria ≈ 5.6 h (epoch 44, 0.7293).

Two controls accompanied the baseline:

- **Protocol B (equal budget):** WHU and Inria stopped at exactly 3,450 optimiser steps — the number the Massachusetts baseline completed — to separate the effect of training amount.
- **Subset-size control:** WHU and Inria trained on random 548-tile subsets (three draws each) to separate the effect of dataset size.

### 4.3 Per-dataset tuning (M4-HPO) — the current baseline

Following the Milestone 4 review, each dataset was tuned separately: a small search over learning rate, weight decay, and optimiser (AdamW and SGD), with the winner per dataset chosen by **validation IoU only**, then retrained with seeds 43 and 44. The full record is in Section 13 of the revised Milestone 4 report and in `training/summaries/m4hpo/`.

| Dataset | Winning setting | Validation IoU (seed 42) | Best epoch | Training time (seed 42) |
|---|---|---|---|---|
| Massachusetts | AdamW, lr 3 × 10⁻⁴, wd 1 × 10⁻⁴ | 0.6656 | 42 | ≈ 19 min |
| WHU | AdamW, lr 3 × 10⁻⁴, wd 1 × 10⁻⁴ | 0.9014 | 45 | ≈ 2.6 h |
| Inria | SGD, lr 1 × 10⁻², momentum 0.9, wd 1 × 10⁻⁴ | 0.7539 | 45 | ≈ 5.5 h |

These nine tuned models (3 datasets × 3 seeds) are the baseline for everything in Milestone 5. Their registry is `training/factor_isolation/models.json`.

### 4.4 Baseline results (Protocol A, seed 42, test IoU)

| Trained on \ Tested on | WHU | Inria | Massachusetts |
|---|---|---|---|
| WHU | **0.8624** | 0.3677 | 0.3959 |
| Inria | 0.6968 | **0.7169** | 0.3052 |
| Massachusetts | 0.5687 | 0.1995 | **0.6665** |

---

## 5. Evaluation Summary (Milestone 5)

Full record: Milestone 5 report (`M5 Updated` tab of the team document) and `training/factor_isolation/` in the repository.

### 5.1 Metrics and protocol

- **Primary metric:** IoU, accumulated over the full test split. Precision, recall and F1 are reported alongside. Pixel accuracy is not reported (buildings cover only ~11–19% of pixels, so it would be misleading).
- **Relative Transfer Drop (RTD):** (in-domain IoU − cross-dataset IoU) / in-domain IoU × 100%.
- **Factor-isolation protocol:** models are frozen. One factor of the *test data* (or of the scoring) is changed at a time; the change in IoU is reported in percentage points (pp), together with the fraction of the pair's drop that the change recovers. Uncertainty is estimated by bootstrap resampling over **source images** (clusters), 1,000 resamples — not over tiles, because tiles cut from one source image are not independent evidence.
- **Identity gate (Phase 0):** before any factor test, the evaluation code had to reproduce the recorded scores of all 9 tuned models on all 3 test sets exactly. It passed 27/27 checks; only then were the factor results trusted.
- All factor settings (ladders, shifts, thresholds) were fixed in advance in `configs/factors.yaml`, before any test result was seen.

### 5.2 Tuned-baseline results (seed 42, test IoU)

| Trained on \ Tested on | WHU | Inria | Massachusetts |
|---|---|---|---|
| WHU | **0.8783** | 0.4022 | 0.3698 |
| Inria | 0.7313 | **0.7394** | 0.3083 |
| Massachusetts | 0.5670 | 0.1952 | **0.6866** |

Tuning raised every in-domain score (+1.59, +2.25, +2.01 pp) but the cross-dataset scores barely moved: the transfer gap did not shrink. This rules out "the models were badly trained" as the explanation for the drop.

### 5.3 Factor-isolation findings

| Factor | Method in one line | Finding |
|---|---|---|
| Resolution (GSD) | Rescale each test image to the training dataset's GSD; the mask is never resampled | Helped only Inria → Massachusetts (+13.84 / +9.41 / +12.00 pp across seeds, 21–32% of that pair's drop). Hurt WHU → Mass, Mass → Inria and Mass → WHU. Pairs already at equal GSD were unchanged, as required |
| Appearance | Recolour each test image to the training dataset's colour statistics (mean/std match and histogram match); reference statistics computed from 500 random **training** tiles only | Largest clean recovery. Mass → Inria +15.23 / +18.30 / +4.28 pp (up to ~39% of the drop); WHU → Inria +7.69 / +11.79 / +8.77 pp. But Mass → WHU got worse (−15 to −20 pp), and for WHU → Mass the matched result was indistinguishable from the self-match placebo, so no conclusion is claimed for that pair |
| Annotation boundaries | Re-score stored predictions against shifted / eroded / dilated masks; boundary-tolerant IoU (dilate both masks by r = 2 px, r = 3 as a check) — definition fixed before any results | Cross-dataset scores barely move under small shifts, while in-domain scores fall steeply. Explaining the large drops would need boundary errors of ≥ 10 px (3–10 m), which the datasets do not have. Annotation differences are therefore not a meaningful cause. One small signal: eroding Massachusetts masks slightly *raises* Inria → Mass IoU, i.e. Massachusetts masks are drawn slightly thick |
| Combined (resolution × appearance) | Both matches applied together (annotation excluded — it changes the answer key, not the image) | Best case Mass → Inria recovered ~53% of the drop, with a positive interaction (+14 to +19 pp). Even combined, at least ~47% of every large drop stayed unexplained |
| Residual | Whatever the factors above do not recover | 46–84% of the drop, depending on the pair (seed 42: Mass → Inria 46.7%, Inria → Mass 63.0%, WHU → Inria 83.8%; above 100% where matching hurt). This is the study's stated limitation on attributing the degradation to individual factors |

Failure shapes differ by pair (seed 42 precision / recall): the WHU model abroad mainly *misses* buildings (e.g. WHU → Inria recall 0.456); the Massachusetts model on WHU *over-claims* area (precision 0.629, recall 0.852); Mass → Inria is poor on both (0.595 / 0.225).

### 5.4 Extra tests (after M5, on the tuned models)

Scripts and results in `training/extra_tests/`. A sanity gate (plain IoU at threshold 0.5 must reproduce the tuned matrix) passed 9/9 before the tests were trusted.

| Test | Finding |
|---|---|
| Decision threshold / calibration | At home, threshold 0.5 is already best (gain ≈ 0). Abroad, the models are under-confident: the best (oracle) threshold recovers WHU → Mass +9.08 pp, Inria → Mass +6.12, WHU → Inria +5.53, Mass → Inria +2.95 — only 6–18% of each drop. The oracle threshold is chosen on the test set itself, so this is an upper bound, not a usable fix |
| Building size + minimum area | Recall rises with building size at home, but cross-dataset recall collapses at *every* size (e.g. WHU → Inria, buildings > 500 m²: recall 0.330 vs 0.850 at Inria home; Inria → Mass found only 4 of 812 buildings < 50 m²). Removing small buildings from both sides changes IoU by at most ~±1.4 pp. Building size does not explain the drop |
| AdaBN | Recomputing BatchNorm running statistics on the target test images (no labels, weights frozen) recovers WHU → Mass +12.11 pp, Mass → Inria +11.31, Inria → Mass +10.07, WHU → Inria +8.27 (17–24% of the drops), at a cost of under 1 pp at home. Mass → WHU gets worse (−4.70). Encoder-only recalibration is weaker. Caveat: AdaBN uses the target test images (unlabelled) — it is transductive — and its result file reports no confidence intervals |

An honest record: the first run of these three scripts contained three small bugs (a missing `model.eval()` in the threshold script, a crash in the size script, a CPU/GPU device error in the AdaBN script). All three were fixed and the tests re-run; the corrected files overwrote the broken ones in place, and the verification above applies to the corrected run (commit `466a9afd`).

---

## 6. Inference Pipeline

### 6.1 How data moves

1. An RGB tile (512 × 512) is loaded and converted to a tensor in [0, 1].
2. The chosen checkpoint is loaded into the U-Net (`build_model` + checkpoint state) and the model is put in evaluation mode.
3. A forward pass produces one logit per pixel; a sigmoid converts logits to probabilities.
4. Pixels with probability above the threshold (0.5) form the binary rooftop mask.
5. For scoring, the mask is compared with the reference mask by the confusion accumulator (true/false positives and false negatives), from which IoU, precision, recall and F1 are computed.

The scoring engine used by every M5 phase is `evaluate_condition()` in `factor_exp/runner.py`; model loading is `load_model()` in `factor_exp/common.py`. Batch evaluation entry points: `src/evaluation/evaluate.py` (per run) and `src/evaluation/make_matrix.py` (full 3 × 3 matrix).

### 6.2 Inference code (simplified from the repository code)

```python
import torch
from src.models.model import build_model

# Load a trained checkpoint (paths come from the model registry,
# e.g. training/factor_isolation/models.json)
model = build_model("unet", pretrained=False)
state = torch.load("path/to/best.pt", map_location="cpu", weights_only=False)
model.load_state_dict(state["model"])
model = model.cuda() if torch.cuda.is_available() else model
model.eval()                      # use stored BatchNorm statistics

with torch.no_grad():
    logits = model(image_tensor)              # image_tensor: 1 × 3 × 512 × 512, in [0, 1]
    probs  = torch.sigmoid(logits)
    mask   = (probs > 0.5)                    # binary rooftop prediction
```

Calling `model.eval()` is essential: without it, BatchNorm uses per-batch statistics and the scores no longer match the recorded results (this exact mistake was caught by the extra-tests sanity gate, Section 5.4).

### 6.3 Speed and size

- Inference latency ≈ 7.90–7.93 ms per tile (≈ 126 tiles/second), measured on the original Protocol A checkpoints. The tuned checkpoints have the same architecture and input size, so the timing carries over.
- Checkpoint size ≈ 119 MB (31,037,633 parameters).

---

## 7. Deployment Details

> **Status: staged on Hugging Face Spaces** (https://huggingface.co/spaces/dutts/dsai-m6-transfer-demo). All demo files, including the three model checkpoints, are uploaded there; the Space serves a static landing page because the free account cannot host a running Gradio Space. The app itself runs locally from the repository's `app/` folder, exactly as described below.

### 7.1 Platform

- **Platform:** Hugging Face Spaces, using the free CPU tier.
- **Framework:** Gradio (a Python UI over the same inference function as Section 6.2).
- **Models hosted:** the three tuned seed-42 checkpoints (WHU-trained, Inria-trained, Massachusetts-trained), ~119 MB each, loaded on demand.

### 7.2 What the demo will do

1. The user uploads an aerial image tile (or picks a bundled example tile from one of the three datasets).
2. The user selects one trained model — or "compare all three".
3. An optional threshold slider (default 0.5) sets the decision cut-off.
4. The app returns, for each selected model: the predicted rooftop mask, an overlay of the mask on the input image, and the predicted building coverage (percentage of pixels predicted as building). In compare mode the three masks are shown side by side, so the cross-dataset behaviour that this project studies is visible directly: the same image, three differently trained models, three different answers.

### 7.3 Running the demo locally (once the app code is added)

```bash
pip install -r requirements.txt   # plus: pip install gradio
python app/app.py                 # then open the local URL printed by Gradio
```

- **Space URL:** https://huggingface.co/spaces/dutts/dsai-m6-transfer-demo (static landing page with all files staged; the Gradio app runs locally from `app/` until the Space can be converted).
- **Limitations of the deployment:** CPU inference is slower than the GPU timing in Section 6.3; the app is a demonstration of the research models, not a production mapping service; predictions on imagery unlike the three training datasets are expected to be poor — that is the project's central finding.

The interface contract (inputs, outputs, programmatic access) is specified in `api_doc.md`; the plain-language walkthrough is in `user_guide.md`.

---

## 8. System Design Considerations

- **Separation of stages.** Data preparation (`src/data/`), model (`src/models/`), training and evaluation (`src/evaluation/`), and test-time experiments (`factor_exp/`) are separate modules with separate entry points. The factor study never retrains anything: it consumes checkpoints and test data and produces scores, so M5 results cannot contaminate M4 training records.
- **Frozen-model principle.** Every M5 and extra-test measurement is a function of (checkpoint, test data, one controlled change). Predictions are cached where a factor only re-scores them (annotation phase), which makes those experiments exact and cheap.
- **Configuration over code.** Experiment settings live in `configs/` (`model.yaml`, `train.yaml`, `inference.yaml`, and `factors.yaml` for the factor study — whose header records that the settings were fixed before any test result was seen). No local absolute paths are used in the pipeline; data locations come from arguments/config.
- **Records as part of the design.** Every run writes its settings and scores next to its outputs (`training/summaries/`, `training/logs/`, per-phase `.txt` findings, and CSV tables), so a reported number can always be traced to the file that produced it.
- **Scalability.** The design scales by adding rows to the model registry (`training/factor_isolation/models.json`) and rows/columns to the transfer matrix; nothing in the evaluation code is specific to three datasets. The binding constraints are storage for checkpoints and the small Massachusetts test set, not the code.
- **Known structural quirks (recorded, not hidden):** `training/factor_isolation/matrix_rtd_identity.csv` contains negative RTD values due to a formatting bug — the correct table is `training/factor_isolation/tables/rtd_matrix.md`. In `tables/combined_2x2.md` the precision/recall columns repeat one condition's values; that table is used for IoU and confidence intervals only.

---

## 9. Error Handling and Monitoring

This is research code, not a production service; there is no uptime monitoring. Correctness is guarded by gates and tests instead:

- **Identity gate (M5 Phase 0):** evaluation code must reproduce all 27 recorded (model, test set) scores before factor results are accepted. Passed 27/27.
- **Sanity gate (extra tests):** plain IoU at threshold 0.5 must reproduce the tuned matrix (9/9 seed-42 pairs) before any extra-test number is used. This gate is what caught the first extra-test run's `model.eval()` bug: its scores did not match the matrix, so its results were discarded and the scripts fixed.
- **Test suite:** `tests/` contains 24 pytest tests, including tests of the factor-isolation code.
- **Run logs:** every phase and test writes a log next to its results (`training/factor_isolation/*.txt`, `training/extra_tests/*_run.log`), including crashes — the failed first extra-test run is documented in the repository history, not deleted.
- **Numerical safeguards:** metrics accumulate integer confusion counts over the full test split (no per-tile averaging); bootstrap intervals are computed over source-image clusters; the Massachusetts test set's small size (40 tiles, 10 clusters) is flagged wherever its numbers are used.
- **Demo:** the Gradio app validates uploads (image type and size), resample non-512 × 512 inputs to the model's input size, and surface load errors in the UI rather than failing silently.

---

## 10. Reproducibility Checklist

Goal: a reviewer starting from a fresh clone can regenerate the reported key results without guessing any step.

| Item | Where / how | Status |
|---|---|---|
| Clone and set up environment | Section 1.3 of this document; `requirements.txt` | Available |
| Dataset download | Source URLs in Section 2.1 and `licenses.md` | Available |
| Dataset preparation | `src/data/check_data.py`, `src/data/dataset.py`; procedure in Section 2.2 | Available |
| Configurations | `configs/model.yaml`, `configs/train.yaml`, `configs/inference.yaml`, `configs/factors.yaml` | In repository |
| Seeds | 42 (main), 43, 44 (repeats) — fixed in configs and recorded per run | In repository |
| Training runs | `src/evaluation/train.py` with the settings of Section 4; per-run logs in `training/logs/` | Available |
| Model checkpoints | Team server; registry with paths in `training/factor_isolation/models.json` | **Not in the GitHub repository** — a fresh clone can regenerate all *tables* from the committed result files, but re-running the factor study itself requires the checkpoints (and prepared data) from the team server |
| Transfer matrix | `src/evaluation/make_matrix.py`; committed results in `training/matrices/` | Available |
| Factor study (M5) | `factor_exp/run_phase0_identity.py` … `run_phase4_combined.py`, `factor_exp/analyze.py`; committed results in `training/factor_isolation/` | Available |
| Extra tests | `training/extra_tests/run_threshold.py`, `run_test2.py`, `run_test3.py`; results in the same folder | Available |
| Verification gates | Phase 0 identity gate (27/27) and extra-tests sanity gate (9/9) — re-running either is the fastest check that a setup is correct | Available |
| Smoke test | `smoke_test.sh` and evidence in `evidence/` | In repository |
| Independent fresh-clone verification | A team member who did not assemble the repository reproduces the key results from these instructions alone, recorded in `REPRODUCIBILITY.md` (who, when, what was reproduced, deviations) | **TODO — to be performed and recorded before submission** |

There is currently no single maintained entry-point script that runs the whole pipeline end to end; the stages are run with the per-stage commands above. (`run_all.sh` at the repository root is a Milestone 4 placeholder and should not be used.)

---

## 11. Contribution Summary

Team members: Bhawani Dutt, Jaival, Prakhar Mishra, Atharva Sarbhukan, Abhishek Rawat. Guide: Prof. M Nagarajan.

Per-member contributions for each milestone are recorded in the Contribution Log sections of the respective milestone reports (Milestones 1–6), and the repository work is attributable through the commit history and the session log (`SESSION_LOG_M4_M5_M5_UPDATED.txt`). This documentation set does not duplicate those records.

---

## 12. Future Work and Maintenance

**Known limitations**

- The largest share of the cross-dataset drop (46–84% by pair) is not explained by resolution, appearance, or annotation boundaries. The factors were tested as global, whole-image properties; per-image and feature-level differences were not isolated.
- The Massachusetts test set is small (40 tiles, 10 source images); all conclusions involving it carry wide confidence intervals.
- AIRS was prepared as a deferred test-only dataset and has not been evaluated.
- AdaBN's gains are transductive (they use the target test images, unlabelled) and reverse on one pair; the threshold result is an oracle bound. Neither is a deployable fix as reported.

**Possible extensions**

- Add AIRS (and further datasets) as additional test columns; the evaluation code needs no changes beyond registry entries.
- Test feature-level explanations for the residual (e.g. per-layer feature distances between datasets) and per-city breakdowns within Inria.
- Package the tuned checkpoints with the demo so the factor experiments can be re-run from the repository alone.

**How to retrain or update the model**

1. Prepare data as in Section 2.2.
2. Train with `src/evaluation/train.py` using the settings of Section 4 (Protocol A for a common-settings baseline, or a per-dataset setting from Section 4.3). Selection is by validation IoU; never select on test.
3. Evaluate with `src/evaluation/evaluate.py` and rebuild the matrix with `src/evaluation/make_matrix.py`.
4. Add the new checkpoints to `training/factor_isolation/models.json` and re-run the Phase 0 identity gate before any factor experiment.

**Maintainers:** Group 10 (members above), under the guidance of Prof. M Nagarajan, DSAI Lab, IIT Madras BS Degree programme.
