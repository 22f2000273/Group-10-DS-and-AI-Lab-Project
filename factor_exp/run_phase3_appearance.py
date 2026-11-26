#!/usr/bin/env python3
"""PHASE 3 — appearance: image-only transforms; train-only reference statistics."""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import Subset

from factor_exp.common import load_model, load_models, reference_iou, write_findings
from factor_exp.config import DATA, FOLDER, OUT, REPO, load_config
from factor_exp.metrics_ext import fraction_recovered
from factor_exp.runner import evaluate_condition, make_subset, write_row
from factor_exp.transforms_app import brightness, cast, contrast, gamma, histogram_match, mean_std_match

sys.path.insert(0, str(REPO))
from src.data.dataset import TileDataset  # noqa: E402

CFG = load_config()
APP = CFG["appearance"]
TABLES = OUT / "tables"
SEED = CFG["seed_for_headlines"]


def build_reference(ds):
    ds_obj = TileDataset(DATA, ds, "train")
    rng = np.random.default_rng(APP["ref_seed"])
    idx = sorted(rng.choice(len(ds_obj), size=min(APP["ref_train_tiles"], len(ds_obj)), replace=False))
    px = np.stack([ds_obj[int(i)]["image"].numpy() for i in idx])  # N,3,512,512 in [0,1]
    mean = px.mean((0, 2, 3)); std = px.std((0, 2, 3))
    cdfs = []
    for c in range(3):
        h, _ = np.histogram(px[:, c].ravel(), bins=256, range=(0, 1))
        cdf = h.cumsum().astype(float); cdfs.append(cdf / cdf[-1])
    p = OUT / f"appearance_ref_{ds}.npz"
    np.savez_compressed(p, mean=mean, std=std, cdfs=np.array(cdfs), n_tiles=len(idx))
    return mean, std, np.array(cdfs)


def main():
    models = load_models()
    refs = {ds: build_reference(ds) for ds in ("whu", "inria", "mass")}
    subsets = {ds: make_subset(ds, CFG["subsets"][ds], CFG["subset_seed"]) for ds in ("whu", "inria", "mass")}
    lines = ["PHASE 3 — appearance (image-only transforms; frozen models)", "",
             "Reference statistics: 500 random TRAIN tiles per dataset (seed 0), never test data.",
             "Self-match control: match B's test images to B's OWN reference (placebo).",
             "Sensitivity to an intervention, not proof of cause.", ""]
    for ds, (mean, std, _) in refs.items():
        lines.append(f"reference {ds}: mean {np.round(mean, 4).tolist()} std {np.round(std, 4).tolist()} "
                     f"saved to appearance_ref_{ds}.npz")
    lines.append("")

    print("appearance sweeps", flush=True)
    for rec in [m for m in models if m["seed"] == SEED]:
        model = load_model(rec)
        tr = rec["train_set"]
        for te in ("whu", "inria", "mass"):
            sub = subsets[te]
            levels = [("brightness", f, lambda x, f=f: brightness(x, f)) for f in APP["brightness"]]
            levels += [("contrast", f, lambda x, f=f: contrast(x, f)) for f in APP["contrast"]]
            levels += [("gamma", f, lambda x, f=f: gamma(x, f)) for f in APP["gamma"]]
            levels += [(f"cast_{c}", 0, lambda x, c=c: cast(x, c)) for c in APP["casts"]]
            for variant, value, tx in levels:
                nz = str(OUT / "per_tile" / "phase3" / f"{tr}_{te}_{variant}_{value}.npz")
                m, _ = evaluate_condition(model, te, image_transform=tx, subset=sub, cache_npz=nz)
                write_row(TABLES / "appearance_rows.csv", tr, SEED, te, "appearance",
                          variant, "strength", value, m, sub is not None, nz)
            print(f"  sweep {tr}->{te} done", flush=True)
        del model

    print("matched appearance + self-match controls", flush=True)
    for rec in models:
        model = load_model(rec)
        tr, seed = rec["train_set"], rec["seed"]
        for te in ("whu", "inria", "mass"):
            if tr == te:
                continue
            for target_ds, prefix in ((tr, "matched"), (te, "self_match")):
                mean, std, cdfs = refs[target_ds]
                variants = [("mean_std", lambda x: mean_std_match(x, mean, std)),
                            ("hist", lambda x: histogram_match(x, cdfs))]
                for variant, tx in variants:
                    name = f"{prefix}_{variant}"
                    nz = str(OUT / "per_tile" / "phase3" / f"{tr}_s{seed}_{te}_{name}.npz")
                    m, _ = evaluate_condition(model, te, image_transform=tx, cache_npz=nz)
                    write_row(TABLES / "appearance_rows.csv", tr, seed, te, "appearance",
                              name, "match", f"to_{target_ds}", m, False, nz)
                    if prefix == "matched":
                        iou_in = reference_iou(rec, tr)
                        iou_cross = reference_iou(rec, te)
                        frac, delta = fraction_recovered(m["iou"], iou_cross, iou_in,
                                                         CFG["fraction_drop_guard"])
                        msg = (f"{tr} s{seed}->{te} matched {variant}: cross {iou_cross:.4f} "
                               f"after {m['iou']:.4f} delta {delta:+.2f} pp fraction {frac}")
                    else:
                        cross = reference_iou(rec, te)
                        msg = (f"{tr} s{seed}->{te} self-match {variant} (placebo): "
                               f"cross {cross:.4f} after {m['iou']:.4f} "
                               f"delta {100 * (m['iou'] - cross):+.2f} pp")
                    lines.append(msg)
                    print(msg, flush=True)
        del model
    write_findings("phase3_appearance.txt", lines)


if __name__ == "__main__":
    main()
