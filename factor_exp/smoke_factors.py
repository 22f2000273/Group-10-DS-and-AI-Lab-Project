#!/usr/bin/env python3
"""Reduced-grid smoke: phases 0-4 on toy data, then analyze.py."""
from __future__ import annotations

import json
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT.parent), str(ROOT)]

import torch  # noqa: E402
from factor_exp import transforms_app, transforms_ann, transforms_res  # noqa: E402
from factor_exp.config import OUT  # noqa: E402
from factor_exp.metrics_ext import fraction_recovered  # noqa: E402
from factor_exp.runner import evaluate_condition, write_row  # noqa: E402
from src.models.model import build_model  # noqa: E402

TOY = ROOT / "smoke"
RES = TOY / "results"
MODELS = {}
for ds in ("whu", "inria", "mass"):
    d = TOY / "toy_runs" / f"unet_{ds}_seed42"
    cfg = json.loads((d / "config.json").read_text())
    m = build_model("unet", pretrained=False)
    m.load_state_dict(torch.load(d / "best.pt", map_location="cpu", weights_only=False)["model"])
    MODELS[ds] = m.cuda() if torch.cuda.is_available() else m


TOY_BATCH = json.loads((TOY / "toy_runs" / "unet_whu_seed42" / "config.json").read_text())["batch_size"]


def rec(ds, test, factor, variant, param, value, metrics, subset, npz=""):
    write_row(RES / f"{factor}_rows.csv", ds, 42, test, factor, variant, param,
              value, metrics, subset, npz)


print("SMOKE phase 0 identity")
for ds, model in MODELS.items():
    ref = json.loads((TOY / "toy_runs" / f"unet_{ds}_seed42" / "results.json").read_text())["test"][ds]["iou"]
    for test in MODELS:
        m, _ = evaluate_condition(model, test, batch_size=TOY_BATCH)
        if test == ds:
            ref = json.loads((TOY / "toy_runs" / f"unet_{ds}_seed42" / "results.json").read_text())["test"][ds]["iou"]
            assert abs(m["iou"] - ref) <= 1e-6, (ds, m["iou"], ref)
        rec(ds, test, "identity", "identity", "none", 0, m, False)
        print(f"  {ds}->{test}: {m['iou']:.6f}")

print("SMOKE phase 1 resolution")
for ds, model in MODELS.items():
    for test in MODELS:
        for variant, tx in (("rescale", transforms_res.rescale(0.3, 1.0, 256)),
                            ("roundtrip", transforms_res.roundtrip_resampler(0.3, 1.0, 256))):
            m, _ = evaluate_condition(model, test, image_transform=tx, subset=[0, 1, 2, 3])
            rec(ds, test, "resolution", variant, "gsd", 1.0, m, True)

print("SMOKE phase 2 boundaries")
for ds, model in MODELS.items():
    for test in MODELS:
        cache = TOY / "pred_cache" / f"{ds}_{test}.pt"
        for variant, mt, mode, extra in (
            ("shift", transforms_ann.MaskShift(2, "right"), "ordinary", {}),
            ("erode", transforms_ann.MaskMorph(1, "erode"), "ordinary", {}),
            ("dilate", transforms_ann.MaskMorph(1, "dilate"), "ordinary", {}),
            ("boundary", None, "boundary", {"boundary_r": 2}),
            ("band", None, "band", {"band_k": 1})):
            m, _ = evaluate_condition(model, test, mask_transform=mt, metric_mode=mode,
                                      pred_cache=str(cache) if variant != "boundary" else None,
                                      **extra)
            rec(ds, test, "annotation", variant, "param", 2, m, False)

print("SMOKE phase 3 appearance")
for ds, model in MODELS.items():
    for test in MODELS:
        m, _ = evaluate_condition(model, test, image_transform=transforms_app.brightness,
                                  subset=[0, 1, 2, 3]) if False else (None, None)
        tx = lambda x: transforms_app.brightness(x, 0.7)
        m, _ = evaluate_condition(model, test, image_transform=tx, subset=[0, 1, 2, 3])
        rec(ds, test, "appearance", "brightness", "strength", 0.7, m, True)

print("SMOKE phase 4 combined")
for ds, model in MODELS.items():
    if ds == "mass":
        continue
    m, _ = evaluate_condition(model, "mass", image_transform=transforms_app.cast,
                              subset=[0, 1, 2, 3]) if False else (None, None)
    tx = lambda x: transforms_app.brightness(x, 0.7)
    m, _ = evaluate_condition(model, "mass", image_transform=tx, subset=[0, 1, 2, 3])
    rec(ds, "mass", "combined", "both", "strength", 0.7, m, True)

print("SMOKE analyze")
os.environ["M5_SMOKE"] = "1"
from factor_exp.analyze import main as analyze_main  # noqa: E402
analyze_main()
print("SMOKE_COMPLETE")
