---
title: Three datasets, three masks, one image
emoji: 🏠
sdk: gradio
sdk_version: 5.50.0
app_file: app.py
---

# Three datasets, three masks, one image

The same aerial tile, run through three U-Nets each trained on a different
dataset, gives three different answers. This demo makes that transfer gap
visible on screen. It is a teaching demo of the project's central finding,
not a production mapping service.

## The three models

All three are the tuned seed-42 winners, selected from
`training/factor_isolation/models.json`:

- **WHU** — AdamW, lr 3e-4, weight decay 1e-4 (validation IoU 0.9014)
- **Inria** — SGD, lr 1e-2, momentum 0.9, weight decay 1e-4 (validation IoU 0.7539)
- **Massachusetts** — AdamW, lr 3e-4, weight decay 1e-4 (validation IoU 0.6656)

They are plain U-Nets (`arch=unet`) trained from scratch, no pretrained weights.
Each checkpoint is loaded on CPU, in evaluation mode, one at a time to keep the
free-tier Space within memory. Logits are converted with sigmoid and thresholded
at the slider value (default 0.5, the value used for all reported results).

## How to use it

Upload a PNG/JPG aerial tile, or click one of the three bundled example tiles.
Pick one model to see its predicted rooftop mask, the mask drawn over the input,
and the predicted building coverage (percent of pixels predicted as building).
Pick `all` to see all three masks side by side, each labelled with the dataset
its model was trained on. The threshold slider runs from 0.05 to 0.95 in steps
of 0.05. Non-512x512 images are resampled to 512x512 before inference.

## Results strip (numbers from the repository)

Tuned test IoU, seed 42; rows = trained on, columns = tested on. Source:
`training/matrices/m4hpo/optimised_matrix.md`, cross-checked against each run's
`results.json` under `runs/hpo/`:

| Trained on \ Tested on | WHU | Inria | Massachusetts |
|---|---|---|---|
| WHU | 0.8783 | 0.4022 | 0.3698 |
| Inria | 0.7313 | 0.7394 | 0.3083 |
| Massachusetts | 0.5670 | 0.1952 | 0.6866 |

The tuned models improved in-domain scores by 1.6–2.3 points on all three
datasets, but the transfer gap did not shrink — a genuine generalisation
problem, not a training-settings artefact (scenario 2). That one-line summary is
the prompt-specified wording for the demo; the matrix values above are the
file-backed numbers.

This demo scores nothing: no ground-truth mask is involved, and IoU is computed
only by the repository evaluation pipeline. A mask shown here is a prediction,
not a measured score.

## Honest limits

This Space runs on the free CPU tier, so it is much slower than the 7.9 ms per
tile GPU timing in the project report. Predictions on imagery unlike the three
training datasets are expected to be poor — that is the project's central
finding, not a bug in the app.
