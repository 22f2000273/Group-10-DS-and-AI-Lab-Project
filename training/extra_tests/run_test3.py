#!/usr/bin/env python3
"""TEST 3 — AdaBN: recalibrate BatchNorm statistics (all vs encoder-only), weights frozen.

For every (model, test set, variant) it:
  1. loads the checkpoint fresh (never overwritten),
  2. resets + re-estimates BN running mean/var with one full pass over the target
     test set (BN layers in train mode; all weights frozen),
  3. evaluates in eval() mode and reports IoU / precision / recall.

Variants:
  * "all"          -> every BatchNorm layer is recalibrated on the target set,
  * "encoder_only" -> only inc + down1..down4 BN layers are recalibrated; decoder
                      (up1..up4) BN keeps its original statistics.

Runs sequentially on one device (GPU if available) to avoid worker thrash/OOM.
"""
from __future__ import annotations

import csv
import os
import sys
from pathlib import Path

import torch
import torch.nn as nn
from tqdm import tqdm

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT.parent), str(ROOT)]

from factor_exp.common import load_model, load_models  # noqa: E402
from factor_exp.config import DATA                    # noqa: E402
from factor_exp.runner import evaluate_condition      # noqa: E402
from torch.utils.data import DataLoader               # noqa: E402
from src.data.dataset import TileDataset              # noqa: E402

OUT = ROOT / "training" / "extra_tests"
FIGS = OUT / "figures" / "adabn"
FIGS.mkdir(parents=True, exist_ok=True)

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
BATCH = int(os.environ.get("ADABN_BATCH", "8"))
VARIANTS = [("all", False), ("encoder_only", True)]
COLS = ["train", "seed", "test", "variant", "iou", "precision", "recall", "n_tiles"]


def selected_bn(model, encoder_only):
    """BN layers to recalibrate. Encoder = inc + down*; decoder = up*."""
    for name, m in model.named_modules():
        if isinstance(m, nn.BatchNorm2d):
            is_encoder = name.startswith("inc") or name.startswith("down")
            if encoder_only and not is_encoder:
                continue
            yield name, m


def reset_bn(model, encoder_only):
    for _, m in selected_bn(model, encoder_only):
        m.running_mean.zero_()
        m.running_var.fill_(1.0)
        m.num_batches_tracked.zero_()


def enable_bn_update(model, encoder_only):
    """Whole net in eval(); only the selected BN layers switch to train().

    Setting the BN children to train() *after* model.eval() is essential — calling
    model.train() afterwards would recursively flip every module back to train.

    momentum=None uses the cumulative moving average, so the reset running stats are
    fully recomputed from the target pass. With the default momentum=0.1 a target
    set with only a handful of batches (Mass: 40 tiles = 5 batches) never recovers
    from the reset and the network collapses to zero predictions.
    """
    model.eval()
    for _, m in selected_bn(model, encoder_only):
        m.train()
        m.momentum = None  # cumulative average => exact BN-stat recomputation


def run_task(rec, te, variant, encoder_only):
    model = load_model(rec).to(DEVICE)
    model.requires_grad_(False)   # weights frozen
    reset_bn(model, encoder_only)
    enable_bn_update(model, encoder_only)

    ds = TileDataset(DATA, te, "test")
    ld = DataLoader(ds, batch_size=BATCH, shuffle=False, num_workers=0)
    with torch.no_grad():  # update BN running stats only; no gradients / weight updates
        for b in tqdm(ld, desc=f"{rec['train_set']}_{rec['seed']}_{te}_{variant}", leave=False):
            _ = model(b["image"].to(DEVICE))  # batch on the model's device

    model.eval()
    m, rows = evaluate_condition(model, te, batch_size=BATCH)
    res = dict(
        train=rec["train_set"], seed=rec["seed"], test=te, variant=variant,
        iou=f"{float(m['iou']):.6f}", precision=f"{float(m['precision']):.6f}",
        recall=f"{float(m['recall']):.6f}", n_tiles=int(m.get("n_tiles", len(rows))),
    )
    del model
    if DEVICE.type == "cuda":
        torch.cuda.empty_cache()
    return res


def main():
    print(f"[ADABN] device = {DEVICE}", flush=True)
    tasks = [(rec, te, variant, enc)
             for rec in load_models()
             for te in ("whu", "inria", "mass")
             for variant, enc in VARIANTS]

    results = []
    for rec, te, variant, enc in tqdm(tasks, desc="adabn tasks"):
        r = run_task(rec, te, variant, enc)
        results.append(r)
        print(f"[ADABN] {r['train']}_s{r['seed']}_{te}_{variant}: "
              f"IoU={r['iou']} P={r['precision']} R={r['recall']}", flush=True)

    results.sort(key=lambda r: (r["train"], int(r["seed"]), r["test"], r["variant"]))
    with open(OUT / "adabn_results.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=COLS)
        w.writeheader()
        w.writerows(results)
    print(f"wrote adabn_results.csv ({len(results)} rows)", flush=True)


if __name__ == "__main__":
    main()
