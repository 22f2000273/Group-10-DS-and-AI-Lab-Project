#!/usr/bin/env python3
"""TEST 3 — AdaBN: recalibrate BN (all vs encoder-only) without updating weights."""
from __future__ import annotations

import sys
import json
import os
import glob
import multiprocessing as mp
from pathlib import Path

import torch
import torch.nn as nn
from concurrent.futures import ProcessPoolExecutor, as_completed
from tqdm import tqdm

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT.parent), str(ROOT)]

from factor_exp.config import DATA, FOLDER          # noqa: E402
from factor_exp.common import load_model, load_models   # noqa: E402
from factor_exp.runner import evaluate_condition      # noqa: E402
from torch.utils.data import DataLoader
from src.data.dataset import TileDataset            # noqa: E402

OUT = ROOT / "training" / "extra_tests"
FIGS = OUT / "figures" / "adabn"
FIGS.mkdir(parents=True, exist_ok=True)
TMP = OUT / "_adabn_tmp"
TMP.mkdir(parents=True, exist_ok=True)


def reset_bn(model: nn.Module):
    for m in model.modules():
        if isinstance(m, nn.BatchNorm2d):
            m.running_mean.zero_()
            m.running_var.fill_(1.0)
            m.num_batches_tracked.zero_()


def set_bn_trainable(model: nn.Module, train_encoder: bool = True):
    for name, m in model.named_modules():
        if isinstance(m, nn.BatchNorm2d):
            m.train() if (train_encoder and "up" not in name) else m.eval()


def _process_task(args):
    """Run a single (model, test, variant) pass. Returns a result dict + writes temp json."""
    torch.set_num_threads(1)
    rec, te, variant, encoder_only, idx = args
    model = load_model(rec).cpu()
    model.requires_grad_(False)
    reset_bn(model)
    set_bn_trainable(model, train_encoder=not encoder_only)

    ds = TileDataset(DATA, te, "test")
    ld = DataLoader(ds, batch_size=8, shuffle=False, num_workers=0)
    model.train()
    with torch.no_grad():
        for batch in tqdm(ld, desc=f"{rec['train_set']}_{rec['seed']}_{te}_{variant}", leave=False):
            _ = model(batch["image"])

    model.eval()
    m, rows = evaluate_condition(model, te)
    res = {
        "train": rec["train_set"],
        "seed": rec["seed"],
        "test": te,
        "variant": variant,
        "iou": float(m["iou"]),
        "precision": float(m["precision"]),
        "recall": float(m["recall"]),
        "per_tile_rows": int(len(rows)),
    }
    # safety net: write per-task result to disk immediately
    tmp_path = TMP / f"adabn_{idx:03d}.json"
    tmp_path.write_text(json.dumps(res))
    return res


def main():
    tasks = []
    idx = 0
    for rec in load_models():
        for te in ("whu", "inria", "mass"):
            for variant, encoder_only in [("all", False), ("encoder_only", True)]:
                tasks.append((rec, te, variant, encoder_only, idx))
                idx += 1

    n_workers = 105
    results = []
    with ProcessPoolExecutor(max_workers=n_workers, mp_context=mp.get_context("fork")) as ex:
        futures = [ex.submit(_process_task, t) for t in tasks]
        for fut in tqdm(as_completed(futures), total=len(futures), desc="adabn tasks"):
            results.append(fut.result())

    # merge into final CSV
    import csv
    results.sort(key=lambda r: (r["train"], r["seed"], r["test"], r["variant"]))
    with open(OUT / "adabn_results.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["train", "seed", "test", "variant", "iou", "precision", "recall", "per_tile_rows"])
        w.writerows(results)

    print(f"wrote adabn_results.csv ({len(results)} rows)", flush=True)


if __name__ == "__main__":
    main()
