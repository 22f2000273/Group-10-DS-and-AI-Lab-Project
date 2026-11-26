#!/usr/bin/env python3
"""PHASE 2 — annotation boundaries: predictions fixed, masks perturbed only."""
from __future__ import annotations

import csv
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

from factor_exp.common import load_model, load_models, write_findings
from factor_exp.config import CFG, OUT
from factor_exp.runner import evaluate_condition, write_row
from factor_exp.transforms_ann import MaskMorph, MaskShift

TABLES = OUT / "tables"
SEED = CFG["seed_for_headlines"]
ANN = CFG["annotation"]


def npz_of(tr, seed, te, variant, value=""):
    return str(OUT / "per_tile" / "phase2" / f"{tr}_s{seed}_{te}_{variant}{value}.npz")


def main():
    models = load_models()
    lines = ["PHASE 2 — annotation boundaries (predictions cached; masks only changed)", "",
             "Shifts: px and metres reported; erode/dilate: disk element; boundary-tolerant:",
             "dilate both prediction and reference by r=2/3 (3x3, r iterations).",
             "Sensitivity to an intervention, not proof of cause.", ""]
    shift_curves = defaultdict(list)

    # 1. seed 42: full diagonal+cross grid, all perturbation levels
    for rec in [m for m in models if m["seed"] == SEED]:
        model = load_model(rec)
        tr = rec["train_set"]
        for te in ("whu", "inria", "mass"):
            cache = str(OUT / "pred_cache" / f"{tr}_{te}.pt")
            base_npz = npz_of(tr, SEED, te, "unmodified")
            base, _ = evaluate_condition(model, te, pred_cache=cache, cache_npz=base_npz)
            write_row(TABLES / "annotation_rows.csv", tr, SEED, te, "annotation",
                      "unmodified", "none", 0, base, False, base_npz)
            for r in ANN["boundary_r"]:
                nz = npz_of(tr, SEED, te, "tolerant_unmodified", r)
                m, _ = evaluate_condition(model, te, pred_cache=cache, metric_mode="boundary",
                                          boundary_r=r, cache_npz=nz)
                write_row(TABLES / "annotation_rows.csv", tr, SEED, te, "annotation",
                          f"boundary_r{r}", "unmodified", r, m, False, nz)

            gsd = CFG["native_gsd_m"][te]
            for d in ANN["shifts_px"]:
                ious = []
                for direction in ANN["shift_directions"]:
                    nz = npz_of(tr, SEED, te, f"shift_{direction}", d)
                    m, _ = evaluate_condition(model, te, mask_transform=MaskShift(d, direction),
                                              pred_cache=cache, cache_npz=nz)
                    write_row(TABLES / "annotation_rows.csv", tr, SEED, te, "annotation",
                              "shift", f"{direction}_{d}px", d, m, False, nz)
                    for r in ANN["boundary_r"]:
                        bz = npz_of(tr, SEED, te, f"shift_{direction}_tol{r}", d)
                        bm, _ = evaluate_condition(model, te, mask_transform=MaskShift(d, direction),
                                                   metric_mode="boundary", boundary_r=r,
                                                   pred_cache=cache, cache_npz=bz)
                        write_row(TABLES / "annotation_rows.csv", tr, SEED, te, "annotation",
                                  f"boundary_r{r}", f"shift_{direction}_{d}px", d, bm, False, bz)
                    ious.append(m["iou"])
                shift_curves[(tr, te)].append((d, float(np.mean(ious)), float(np.min(ious)), gsd))
                lines.append(f"{tr}->{te} shift {d}px ({d * gsd:.2f} m): mean IoU {np.mean(ious):.4f}, "
                             f"worst direction {np.min(ious):.4f}")

            for r in ANN["morph_radii"]:
                for op in ("erode", "dilate"):
                    nz = npz_of(tr, SEED, te, f"{op}_{r}")
                    m, _ = evaluate_condition(model, te, mask_transform=MaskMorph(r, op),
                                              pred_cache=cache, cache_npz=nz)
                    write_row(TABLES / "annotation_rows.csv", tr, SEED, te, "annotation",
                              op, "radius", r, m, False, nz)
                    lines.append(f"{tr}->{te} {op} r={r} disk: IoU {m['iou']:.4f} "
                                 f"({r * gsd:.2f} m); tiles scored {m['n_tiles']}")
            for k in ANN["band_k"]:
                nz = npz_of(tr, SEED, te, "band", k)
                m, _ = evaluate_condition(model, te, metric_mode="band", band_k=k,
                                          pred_cache=cache, cache_npz=nz)
                write_row(TABLES / "annotation_rows.csv", tr, SEED, te, "annotation",
                          "band_tolerant", "k", k, m, False, nz)
            print(f"  pair {tr}->{te} done", flush=True)
        del model

    # 2. all seeds: unmodified + tolerant rows only (full sets)
    for rec in [m for m in models if m["seed"] != SEED]:
        model = load_model(rec)
        tr, seed = rec["train_set"], rec["seed"]
        for te in ("whu", "inria", "mass"):
            cache = str(OUT / "pred_cache" / f"{tr}_s{seed}_{te}.pt")
            nz = npz_of(tr, seed, te, "unmodified")
            m, _ = evaluate_condition(model, te, pred_cache=cache, cache_npz=nz)
            write_row(TABLES / "annotation_rows.csv", tr, seed, te, "annotation",
                      "unmodified", "none", 0, m, False, nz)
            for r in ANN["boundary_r"]:
                bz = npz_of(tr, seed, te, "tolerant_unmodified", r)
                bm, _ = evaluate_condition(model, te, pred_cache=cache, metric_mode="boundary",
                                           boundary_r=r, cache_npz=bz)
                write_row(TABLES / "annotation_rows.csv", tr, seed, te, "annotation",
                          f"boundary_r{r}", "unmodified", r, bm, False, bz)
        del model

    # 3. equivalent-perturbation reference from each diagonal shift curve
    lines += ["", "Equivalent-perturbation reference (scale reference only: not evidence that "
             "datasets use different conventions):"]
    with open(TABLES / "identity_rows.csv") as f:
        ids = {(r["train_set"], int(r["seed"]), r["test_set"]): float(r["iou"])
               for r in csv.DictReader(f)}
    for tr in ("whu", "inria", "mass"):
        diag = sorted(shift_curves.get((tr, tr), []))
        for te in ("whu", "inria", "mass"):
            if tr == te or not diag:
                continue
            cross_drop = ids[(tr, SEED, tr)] - ids[(tr, SEED, te)]
            xs = [d for d, _, _, _ in diag]
            ys = [ids[(tr, SEED, tr)] - mean for _, mean, _, _ in diag]
            eq_px = float(np.interp(cross_drop, ys, xs))
            eq_m = eq_px * CFG["native_gsd_m"][te]
            lines.append(f"{tr}->{te}: cross drop {cross_drop * 100:.2f} pp = shift of "
                         f"{eq_px:.2f} px ({eq_m:.2f} m) on {tr} diagonal curve. "
                         "Scale reference only: not evidence that datasets use different conventions.")
    write_findings("phase2_annotation.txt", lines)


if __name__ == "__main__":
    main()
