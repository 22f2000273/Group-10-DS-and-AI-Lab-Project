#!/usr/bin/env python3
"""M5 Phase 2 driver — run all three experiments at all levels on all 9 pairs.

Test-time only: three frozen baselines x three test sets. One unmodified
inference pass per pair; the stored predictions are then reused for resolution
(re-inference per level), appearance (re-inference per level) and boundaries
(re-score only). No model is retrained. Outputs are per-pair JSONs under
training/factor_sensitivity/results/ plus prediction caches for Phase 3.
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import torch

from src.data.dataset import TileDataset, make_loader
from src.evaluation.factor_sensitivity import (
    LEVELS, build_model_from_ckpt, collect_predictions, image_transform,
    score, score_boundary_level,
)

REPO = Path(__file__).resolve().parents[2]
OUT = REPO / "training" / "factor_sensitivity"
DATA = Path("/home/bcilab/DSAI/data_view")
CFG = json.loads((REPO / "configs" / "factor_sensitivity.json").read_text())
TRAIN = ("mass", "whu", "inria")
TEST = ("whu", "inria", "mass")


def run():
    torch.backends.cudnn.benchmark = False
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    results_dir = OUT / "results"
    results_dir.mkdir(parents=True, exist_ok=True)
    models = {}
    levels = {k: fn(CFG) for k, fn in LEVELS.items()}
    boundary_rs = CFG["boundary"]["boundary_tolerant_r"]

    for train in TRAIN:
        ckpt = REPO / "runs" / "baseline" / f"unet_{train}_seed42" / "best.pt"
        if train not in models:
            models[train] = build_model_from_ckpt(ckpt).to(device).eval()
        model = models[train]
        for test in TEST:
            t0 = time.time()
            print(f"[START] train={train} test={test}", flush=True)
            ld = make_loader(TileDataset(DATA, test, "test"), batch_size=8,
                             shuffle=False, num_workers=0, seed=0)
            with torch.no_grad():
                preds, masks, names = collect_predictions(model, ld, device)
            base = score(preds, masks, CFG, boundary_rs=boundary_rs)
            res = {exp: {"baseline": base, "levels": {}} for exp in LEVELS}

            for exp in ("resolution", "appearance"):
                for name, level in levels[exp].items():
                    tx = image_transform(exp, level, CFG)
                    if tx is None:
                        after = base
                    else:
                        with torch.no_grad():
                            p2, _, _ = collect_predictions(model, ld, device, image_transform=tx)
                        after = score(p2, masks, CFG)
                    res[exp]["levels"][name] = {
                        "tiles_total": len(names), "tiles_scored": len(names),
                        "tiles_excluded_emptied": 0,
                        "before_iou": base["iou"], "after_iou": after["iou"],
                        "delta_iou_pp": 100 * (after["iou"] - base["iou"]),
                        "after_precision": after["precision"], "after_recall": after["recall"],
                    }

            for name, level in levels["boundary"].items():
                if name == "unmodified":
                    continue
                before, after, emptied = score_boundary_level(preds, masks, level, CFG)
                res["boundary"]["levels"][name] = {
                    "tiles_total": len(names),
                    "tiles_scored": int(before["n_pixels"] // (CFG["tile_size"] ** 2)),
                    "tiles_excluded_emptied": emptied,
                    "before_iou": before["iou"], "after_iou": after["iou"],
                    "delta_iou_pp": 100 * (after["iou"] - before["iou"]),
                    "after_precision": after["precision"], "after_recall": after["recall"],
                    "boundary_tolerant_iou_after": after["boundary_tolerant_iou"],
                    "boundary_tolerant_iou_before": before["boundary_tolerant_iou"],
                }

            for exp in LEVELS:
                path = results_dir / f"{exp}_{train}_{test}.json"
                path.write_text(json.dumps({
                    "experiment": exp, "train_set": train, "test_set": test,
                    "checkpoint": str(ckpt), "threshold": CFG["threshold"],
                    "baseline_unmodified": base, "levels": res[exp]["levels"],
                }, indent=2) + "\n")
            cache = results_dir / f"preds_{train}_{test}.pt"
            torch.save({"preds": preds, "masks": masks, "names": names}, cache)
            print(f"[DONE] train={train} test={test} base_iou={base['iou']:.4f} "
                  f"levels={{{', '.join(str(len(res[e]['levels'])) for e in LEVELS)}}} "
                  f"({time.time() - t0:.1f}s)", flush=True)

    print("PHASE_2_INFERENCE_COMPLETE", flush=True)


if __name__ == "__main__":
    run()
