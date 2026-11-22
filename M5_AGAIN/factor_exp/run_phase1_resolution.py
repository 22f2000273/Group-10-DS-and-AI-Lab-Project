#!/usr/bin/env python3
"""PHASE 1 — resolution: rescale/roundtrip sweeps + matched-GSD headline."""
from __future__ import annotations

import csv
import sys
from pathlib import Path

from factor_exp.common import load_model, load_models, reference_iou, write_findings
from factor_exp.config import CFG, OUT
from factor_exp.metrics_ext import fraction_recovered
from factor_exp.runner import evaluate_condition, make_subset, write_row
from factor_exp.transforms_res import ImageResampler, rescale, roundtrip_resampler

TABLES = OUT / "tables"
SEED = CFG["seed_for_headlines"]


def main():
    models = load_models()
    subsets = {ds: make_subset(ds, CFG["subsets"][ds], CFG["subset_seed"]) for ds in ("whu", "inria", "mass")}
    for ds, sub in subsets.items():
        p = OUT / "subsets" / f"{ds}_500.csv"
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text("index\n" + "\n".join(str(i) for i in (sub or [])) + "\n")
    headline = [m for m in models if m["seed"] == SEED]
    lines = ["PHASE 1 — resolution (image transforms only; frozen models)", "",
             "Sweeps: fixed subsets (seed 0), seed 42 only. Headlines: FULL test sets, all seeds.",
             "Sensitivity to an intervention, not proof of cause.", "", "Subset sizes:",
             *[f"  {k}: {len(v) if v else 'all'}" for k, v in subsets.items()], ""]

    print("resolution sweeps", flush=True)
    for rec in headline:
        model = load_model(rec)
        gsd = CFG["native_gsd_m"][rec["train_set"]]
        for test in ("whu", "inria", "mass"):
            sub = subsets[test]
            for g in CFG["target_gsds_m"]:
                for variant in ("rescale", "roundtrip"):
                    if abs(g - CFG["native_gsd_m"][test]) < 1e-9:
                        continue
                    if variant == "rescale":
                        tx = rescale(CFG["native_gsd_m"][test], g)
                    else:
                        tx = roundtrip_resampler(CFG["native_gsd_m"][test], g)
                    npz = str(OUT / "per_tile" / "phase1" /
                              f"{rec['train_set']}_{test}_g{g}_{variant}.npz")
                    m, _ = evaluate_condition(model, test, image_transform=tx,
                                              subset=sub, cache_npz=npz)
                    write_row(TABLES / "resolution_rows.csv", rec["train_set"], SEED, test,
                              "resolution", variant, "target_gsd", g, m, sub is not None, npz)
            print(f"  sweep {rec['train_set']}->{test} done", flush=True)
        del model

    print("matched-GSD headline", flush=True)
    for rec in models:
        model = load_model(rec)
        tr = rec["train_set"]
        for test in ("whu", "inria", "mass"):
            if tr == test:
                continue
            g_in, g_te = CFG["native_gsd_m"][tr], CFG["native_gsd_m"][test]
            equal = abs(g_in - g_te) < 1e-9
            tx = None if equal else rescale(g_te, g_in)
            label = "equal_GSD_control" if equal else "matched_gsd"
            npz = str(OUT / "per_tile" / "phase1" /
                      f"{tr}_s{rec['seed']}_{test}_matched.npz")
            m, _ = evaluate_condition(model, test, image_transform=tx, cache_npz=npz)
            write_row(TABLES / "resolution_rows.csv", tr, rec["seed"], test,
                      "resolution", label, "target_gsd", g_in, m, False, npz)
            iou_in = reference_iou(rec, tr)
            iou_cross = reference_iou(rec, test)
            frac, delta = fraction_recovered(m["iou"], iou_cross, iou_in,
                                             CFG["fraction_drop_guard"])
            lines.append(f"{tr} s{rec['seed']}->{test} [{label}] GSD {g_te}->{g_in}: "
                         f"cross {iou_cross:.4f} after {m['iou']:.4f} delta {100 * delta:+.2f} pp "
                         f"fraction {frac}; in {iou_in:.4f}")
            print(lines[-1], flush=True)
        del model

    write_findings("phase1_resolution.txt", lines)


if __name__ == "__main__":
    main()
