# Project Overview

**Understanding Cross-Domain Generalization in Semantic Segmentation: A Study Using Aerial Rooftop Imagery**

Group 10 — Data Science and AI Lab (DSAI Lab), IIT Madras BS Degree
Project guide: Prof. M Nagarajan
Team: Bhawani Dutt, Jaival, Prakhar Mishra, Atharva Sarbhukan, Abhishek Rawat

Repository: `Group-10-DS-and-AI-Lab-Project` (GitHub)

---

## 1. Purpose

A building-segmentation model trained on aerial images from one dataset usually performs well on that same dataset and poorly on another. This project measures that drop and investigates what causes it.

**Research question:** *To what extent can differences in image resolution, appearance, and annotation boundaries help explain cross-dataset performance degradation in rooftop segmentation, and what limitations remain in attributing the degradation to individual factors?*

The project does not propose a new architecture. One standard model — a plain U-Net trained from scratch — is trained separately on three rooftop/building datasets and tested on all three, so that differences in scores can be attributed to the datasets themselves, not to the method.

The work was carried out in stages:

| Stage | What was done |
|---|---|
| M4 | Baseline training runs under one common protocol (Protocol A); 3 × 3 train/test transfer matrix; controls for training amount and dataset size |
| M4-HPO | Per-dataset hyperparameter tuning, winners selected by validation IoU only; a second transfer matrix from the tuned models |
| M5 | Test-time factor-isolation study on frozen models: resolution (GSD), appearance, and annotation boundaries varied one factor at a time, then combined |
| M5 extra tests | Three follow-up tests on the tuned models: decision-threshold sweep, building-size analysis, and AdaBN (BatchNorm statistic recalibration) |
| M6 | Deployment (demo application) and this documentation set |

## 2. Architecture summary

The system has four parts: a data pipeline that prepares tiles, a training pipeline that produces checkpoints, an evaluation pipeline that scores checkpoints on test sets, and a test-time experiment package that re-scores frozen checkpoints under controlled changes. A demo application sits on top of the evaluation code (Section 6 of `technical_doc.md`).

```
                        ┌─────────────────────────────┐
   Dataset sources      │  Data preparation (M2)      │
   (WHU / Inria /  ───►  │  src/data/check_data.py     │  512 × 512 PNG tiles
   Massachusetts)       │  source-image-level splits  │  + metadata.csv
                        └──────────────┬──────────────┘
                                       │ tiles (train / val / test)
                                       ▼
                        ┌─────────────────────────────┐
                        │  Training (M4, M4-HPO)      │
                        │  src/models/model.py (U-Net)│
                        │  src/evaluation/train.py    │  seeds 42 / 43 / 44
                        └──────────────┬──────────────┘
                                       │ checkpoints (best.pt, ~119 MB)
                                       ▼
                        ┌─────────────────────────────┐
                        │  Evaluation                 │  IoU / precision /
                        │  src/evaluation/evaluate.py │  recall / F1 per pair
                        │  src/evaluation/make_matrix │
                        └──────┬───────────────┬──────┘
                               │               │
                               ▼               ▼
                  ┌──────────────────┐  ┌────────────────────────┐
                  │ Transfer matrix  │  │ Factor isolation (M5)  │
                  │ training/        │  │ factor_exp/            │
                  │ matrices/        │  │ training/factor_       │
                  │                  │  │ isolation/, extra_tests│
                  └──────────────────┘  └────────────────────────┘

   Demo (M6): aerial tile ─► Gradio app ─► chosen checkpoint ─►
   predicted rooftop mask + overlay (see technical_doc.md, Section 7)
```

## 3. Components and their status

| Component | Location | Status |
|---|---|---|
| Data preparation code | `src/data/` | In repository; prepared data itself is kept on the team server (several GB, not in the repo) |
| Model definition | `src/models/model.py` | In repository |
| Training code | `src/evaluation/train.py` | In repository |
| Evaluation code | `src/evaluation/evaluate.py`, `metrics.py`, `make_matrix.py` | In repository |
| Factor-isolation package (M5) | `factor_exp/` (repository root) | In repository |
| Extra-tests scripts | `training/extra_tests/` (`run_threshold.py`, `run_test2.py`, `run_test3.py`) | In repository |
| Experiment records and results | `training/` (`summaries/`, `logs/`, `matrices/`, `figures/`, `factor_isolation/`, `extra_tests/`) | In repository |
| Model checkpoints | Team server (`runs/`, referenced by `training/factor_isolation/models.json`) | Not in the GitHub repository (see Reproducibility Checklist) |
| Demo application | Hugging Face Spaces (Gradio) | **Staged** at https://huggingface.co/spaces/dutts/dsai-m6-transfer-demo with all files and checkpoints; the Space serves a static landing page because the free account cannot host a running Gradio Space, so the app runs locally from `app/` |

## 4. Key results (summary)

Test IoU, seed 42. Rows = dataset the model was trained on, columns = dataset it was tested on.

**Tuned models (current baseline, M4-HPO winners):**

| Trained on \ Tested on | WHU | Inria | Massachusetts |
|---|---|---|---|
| WHU | **0.8783** | 0.4022 | 0.3698 |
| Inria | 0.7313 | **0.7394** | 0.3083 |
| Massachusetts | 0.5670 | 0.1952 | **0.6866** |

Main findings:

- Four of the six cross-dataset pairs lose 54–72% of their in-domain score (Relative Transfer Drop). Tuning improved in-domain scores on all three datasets (+1.6 to +2.3 points) but did not close the cross-dataset gap, so the drop is a genuine generalisation problem, not a training-settings artefact.
- Of the three factors tested in M5, **appearance** (image colour/brightness statistics) is the largest cleanly attributable cause: matching appearance recovered up to about one-third of the drop on the pairs tested on Inria.
- **Resolution (GSD) matching** helped only one pair (Inria → Massachusetts, about one-third of its drop) and hurt several others.
- **Annotation-boundary** differences explain very little: explaining the large drops would require boundary errors of 10 pixels or more, which the datasets do not have.
- The largest share of the drop — **46–84% depending on the pair — remains unexplained** by these three factors (the residual). This limitation is a result of the study, not an omission.
- Follow-up tests: choosing the best possible decision threshold per pair recovers only 6–18% of the drop (an upper bound, not a usable fix); building size does not explain the drop; recalibrating BatchNorm statistics on the target test images (AdaBN, no labels, no training) recovers 17–24% of the drop on four cross-dataset pairs, but hurts one pair (Massachusetts → WHU, −4.70 points).

Full numbers and method are in `technical_doc.md`, Sections 4 and 5.

## 5. How to use this documentation

| File | Contents |
|---|---|
| `overview.md` | This file — purpose, architecture, components, headline results |
| `technical_doc.md` | Environment setup, data pipeline, model, training and evaluation summaries, inference, deployment details, design, error handling, reproducibility checklist, contributions, future work |
| `user_guide.md` | Plain-language guide to the demo application |
| `api_doc.md` | Demo interface specification (inputs/outputs) and programmatic use |
| `licenses.md` | Code licence, dataset licences and citations |
