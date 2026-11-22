#!/usr/bin/env python3
"""PHASE 4 — combined 2x2: native/matched-GSD x native/matched-appearance (mean/std)."""
from __future__ import annotations

import csv
import sys
from pathlib import Path

import numpy as np

from factor_exp.common import load_model, load_models, reference_iou, write_findings
from factor_exp.config import OUT, load_config
from factor_exp.runner import evaluate_condition, write_row
from factor_exp.transforms_app import mean_std_match
from factor_exp.transforms_res import rescale

CFG = load_config()
TABLES = OUT / "tables"


def lookup(factor, variant, tr, seed, te):
    with open(TABLES / f"{factor}_rows.csv") as f:
        for r in csv.DictReader(f):
            if (r["train_set"] == tr and int(r["seed"]) == seed and r["test_set"] == te
                    and r["variant"] == variant and r["subset"] == "0"):
                return float(r["iou"])
    return None


class Composed:
    needs_batch1 = True

    def __init__(self, resampler, app_fn):
        self.resampler, self.app_fn = resampler, app_fn

    def __call__(self, img):
        return self.app_fn(self.resampler(img))

    def postprocess(self, logits):
        return self.resampler.postprocess(logits)


def main():
    models = load_models()
    lines = ["PHASE 4 — combined 2x2 (FULL test sets, all seeds)", "",
             "matched-appearance = mean/std variant (fixed by rule, not chosen by test score).",
             "interaction = delta_both - delta_res - delta_app; remaining drop = IoU_in - IoU_both.",
             "Unexplained residual = geography, sensor, labels and everything else; not attributable.",
             "Sensitivity to an intervention, not proof of cause.", ""]
    for rec in models:
        tr, seed = rec["train_set"], rec["seed"]
        mean, std = np.load(OUT / f"appearance_ref_{tr}.npz")["mean"], np.load(OUT / f"appearance_ref_{tr}.npz")["std"]
        model = load_model(rec)
        for te in ("whu", "inria", "mass"):
            if tr == te:
                continue
            native = lookup("identity", "identity", tr, seed, te)
            res_iou = lookup("resolution", "matched_gsd", tr, seed, te)
            if res_iou is None:
                res_iou = lookup("resolution", "equal_GSD_control", tr, seed, te)
            app_iou = lookup("appearance", "matched_mean_std", tr, seed, te)
            if native is None or res_iou is None or app_iou is None:
                lines.append(f"SKIP {tr} s{seed}->{te}: missing prior cells")
                continue
            gsd_in = CFG["native_gsd_m"][tr]
            resampler = rescale(CFG["native_gsd_m"][te], gsd_in)
            tx = Composed(resampler, lambda x: mean_std_match(x, mean, std))
            nz = str(OUT / "per_tile" / "phase4" / f"{tr}_s{seed}_{te}_both.npz")
            m, _ = evaluate_condition(model, te, image_transform=tx, cache_npz=nz)
            for variant, iou, npz in (("native", native, ""), ("matched_gsd", res_iou, ""),
                                      ("matched_mean_std", app_iou, ""), ("both", m["iou"], nz)):
                write_row(TABLES / "combined_rows.csv", tr, seed, te, "combined", variant,
                          "none", 0, {"n_tiles": m["n_tiles"], "iou": iou, "f1": m["f1"],
                                      "precision": m["precision"], "recall": m["recall"],
                                      "tp": m["tp"], "fp": m["fp"], "fn": m["fn"]}, False, npz)
            d_res, d_app, d_both = res_iou - native, app_iou - native, m["iou"] - native
            inter = d_both - d_res - d_app
            iou_in = reference_iou(rec, tr)
            resid = iou_in - m["iou"]
            lines.append(f"{tr} s{seed}->{te}: native {native:.4f} res {res_iou:.4f} "
                         f"app {app_iou:.4f} both {m['iou']:.4f} | delta_res {d_res * 100:+.2f} pp, "
                         f"delta_app {d_app * 100:+.2f} pp, delta_both {d_both * 100:+.2f} pp, "
                         f"interaction {inter * 100:+.2f} pp, unexplained residual {resid * 100:+.2f} pp")
            print(lines[-1], flush=True)
        del model
    write_findings("phase4_combined.txt", lines)


if __name__ == "__main__":
    main()
