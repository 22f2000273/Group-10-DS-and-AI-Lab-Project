#!/usr/bin/env python3
"""TEST 2 — size-bin recall + minimum-area sweep with bootstrap CIs (no training).

Reads the probability cache written by run_threshold.py (Test 1). For every
(model, test) pair it emits:
  * one native baseline row (IoU / precision / recall @ 0.5),
  * one row per GT-component size bin (<50, 50-150, 150-500, >500 m2),
  * one row per minimum-area sweep (drop GT & pred components < 15/30/50 m2),
    with a paired cluster-bootstrap 95% CI on the IoU delta vs the baseline.
"""
from __future__ import annotations

import csv
import sys
from collections import defaultdict
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.ndimage import label as scipy_label

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT.parent), str(ROOT)]

from factor_exp.metrics_ext import iou_from_counts, paired_delta_ci  # noqa: E402

OUT = ROOT / "training" / "extra_tests"
CACHE = OUT / "prob_cache"
FIGS = OUT / "figures" / "size_bins"
RESULTS = OUT / "size_bin_results.csv"
FIGS.mkdir(parents=True, exist_ok=True)

STRUCT = np.array([[0, 1, 0], [1, 1, 1], [0, 1, 0]], dtype=bool)
BIN_LABELS = ["<50", "50-150", "150-500", ">500"]
BIN_EDGES = [(0, 50), (50, 150), (150, 500), (500, np.inf)]
AREA_SWEEPS = [15, 30, 50]  # m²
GSD = {"whu": 0.3, "inria": 0.3, "mass": 1.0}  # metres / pixel


def bin_of(area):
    for lbl, (lo, hi) in zip(BIN_LABELS, BIN_EDGES):
        if lo <= area < hi:
            return lbl
    return BIN_LABELS[-1]


def label_components(mask):
    return scipy_label(mask, structure=STRUCT)


def found_mask(gt_lab, n_gt, pred_lab, n_pred, gt_px, pred_px):
    """For each GT component: True if some pred component overlaps it with IoU > 0.5.

    Vectorised via a label co-occurrence histogram (no per-component image scans).
    Returns an all-False array of length n_gt when either side is empty — never
    indexes an empty array.
    """
    found = np.zeros(n_gt, dtype=bool)
    if n_gt == 0 or n_pred == 0:
        return found
    comb = gt_lab.ravel().astype(np.int64) * (n_pred + 1) + pred_lab.ravel().astype(np.int64)
    ov = np.bincount(comb, minlength=(n_gt + 1) * (n_pred + 1)).reshape(n_gt + 1, n_pred + 1)[1:, 1:]
    ga = gt_px[1:][:, None]
    pa = pred_px[1:][None, :]
    union = ga + pa - ov
    iou = np.divide(ov, union, out=np.zeros_like(ov, dtype=np.float64), where=union > 0)
    return np.any(iou > 0.5, axis=1)


def kept_binary(lab, n, px, min_area_m2, gsd):
    """Binary mask keeping only connected components whose area >= min_area_m2."""
    if n == 0:
        return np.zeros(lab.shape, dtype=bool)
    keep = np.concatenate([[False], (px[1:] * (gsd ** 2)) >= min_area_m2])
    return keep[lab]


def process_pair(rec, te, z):
    tr, seed = rec["train_set"], rec["seed"]
    P, M = z["probs"], z["masks"]
    clusters = np.asarray(z["clusters"])
    gsd = GSD[te]
    N = P.shape[0]

    base_tp = np.zeros(N, np.int64); base_fp = np.zeros(N, np.int64); base_fn = np.zeros(N, np.int64)
    sweep_tp = {x: np.zeros(N, np.int64) for x in AREA_SWEEPS}
    sweep_fp = {x: np.zeros(N, np.int64) for x in AREA_SWEEPS}
    sweep_fn = {x: np.zeros(N, np.int64) for x in AREA_SWEEPS}
    bin_total = defaultdict(int)
    bin_found = defaultdict(int)

    for i in range(N):
        gt = M[i, 0] > 0
        pr = P[i, 0] > 0.5
        tp = int((pr & gt).sum()); fp = int((pr & ~gt).sum()); fn = int((~pr & gt).sum())
        base_tp[i], base_fp[i], base_fn[i] = tp, fp, fn

        gt_lab, n_gt = label_components(gt)
        pred_lab, n_pred = label_components(pr)
        gt_px = np.bincount(gt_lab.ravel(), minlength=n_gt + 1)
        pred_px = np.bincount(pred_lab.ravel(), minlength=n_pred + 1)

        if n_gt > 0:
            gt_area = gt_px[1:] * (gsd ** 2)
            found = found_mask(gt_lab, n_gt, pred_lab, n_pred, gt_px, pred_px)
            for ci in range(n_gt):
                lbl = bin_of(float(gt_area[ci]))
                bin_total[lbl] += 1
                if found[ci]:
                    bin_found[lbl] += 1

        for x in AREA_SWEEPS:
            gs = kept_binary(gt_lab, n_gt, gt_px, x, gsd)
            ps = kept_binary(pred_lab, n_pred, pred_px, x, gsd)
            t = int((ps & gs).sum()); f = int((ps & ~gs).sum()); n = int((~ps & gs).sum())
            sweep_tp[x][i], sweep_fp[x][i], sweep_fn[x][i] = t, f, n

    tp, fp, fn = int(base_tp.sum()), int(base_fp.sum()), int(base_fn.sum())
    base_iou = iou_from_counts(tp, fp, fn)
    base_prec = tp / (tp + fp) if (tp + fp) else float("nan")
    base_rec = tp / (tp + fn) if (tp + fn) else float("nan")

    rows = [dict(train=tr, seed=seed, test=te, row_type="baseline", bin_label="", min_area_m2="",
                 n_tiles=N, found="", total="", recall=f"{base_rec:.6f}", precision=f"{base_prec:.6f}",
                 iou=f"{base_iou:.6f}", iou_delta_pp="", delta_ci_95pp="")]

    for lbl in BIN_LABELS:
        tot = bin_total.get(lbl, 0); fnd = bin_found.get(lbl, 0)
        rec_ = fnd / tot if tot > 0 else float("nan")
        rows.append(dict(train=tr, seed=seed, test=te, row_type="size_bin", bin_label=lbl,
                         min_area_m2="", n_tiles=N, found=fnd, total=tot, recall=f"{rec_:.6f}",
                         precision="", iou="", iou_delta_pp="", delta_ci_95pp=""))

    for x in AREA_SWEEPS:
        t, f, n = int(sweep_tp[x].sum()), int(sweep_fp[x].sum()), int(sweep_fn[x].sum())
        iou = iou_from_counts(t, f, n)
        prec = t / (t + f) if (t + f) else float("nan")
        rec_ = t / (t + n) if (t + n) else float("nan")
        lo, hi = paired_delta_ci((sweep_tp[x], sweep_fp[x], sweep_fn[x]),
                                 (base_tp, base_fp, base_fn), clusters, B=1000, seed=0)
        rows.append(dict(train=tr, seed=seed, test=te, row_type="min_area_sweep", bin_label="",
                         min_area_m2=x, n_tiles=N, found="", total="", recall=f"{rec_:.6f}",
                         precision=f"{prec:.6f}", iou=f"{iou:.6f}",
                         iou_delta_pp=f"{100 * (iou - base_iou):+.2f}",
                         delta_ci_95pp=f"[{100 * lo:+.2f}, {100 * hi:+.2f}] pp"))

    print(f"[SIZE] {tr}_s{seed}_{te}: {N} tiles | size-bin recall + {len(AREA_SWEEPS)} min-area sweeps",
          flush=True)
    return rows


def make_figures(rows):
    """recall_<test>.png (per size bin) and min_area_<test>.png (sweep vs baseline)."""
    by_test = defaultdict(lambda: defaultdict(list))       # te -> bin -> [recall]
    sweep = defaultdict(lambda: defaultdict(list))          # te -> x -> [iou]
    for r in rows:
        te = r["test"]
        if r["row_type"] == "size_bin" and r["recall"] not in ("", "nan"):
            v = float(r["recall"])
            if not np.isnan(v):
                by_test[te][r["bin_label"]].append(v)
        elif r["row_type"] == "min_area_sweep":
            sweep[te][int(r["min_area_m2"])].append(float(r["iou"]))
        elif r["row_type"] == "baseline":
            sweep[te][0].append(float(r["iou"]))

    for te in ("whu", "inria", "mass"):
        fig, ax = plt.subplots(figsize=(5.2, 3.4))
        means = []; stds = []
        for lbl in BIN_LABELS:
            vals = by_test[te].get(lbl, [])
            means.append(np.mean(vals) if vals else np.nan)
            stds.append(np.std(vals) if vals else 0.0)
        x = np.arange(len(BIN_LABELS))
        ax.bar(x, means, yerr=stds, capsize=3, color="#4c72b0")
        ax.set_xticks(x); ax.set_xticklabels(BIN_LABELS)
        ax.set_ylim(0, 1); ax.set_xlabel("GT component size (m²)")
        ax.set_ylabel("Recall (IoU>0.5 per component)")
        ax.set_title(f"{te} — recall by building size (mean±std over 9 models)")
        ax.grid(alpha=0.3, axis="y"); fig.tight_layout()
        fig.savefig(FIGS / f"recall_{te}.png", dpi=130); plt.close(fig)

        fig, ax = plt.subplots(figsize=(5.2, 3.4))
        xs = [0] + AREA_SWEEPS
        means = [np.mean(sweep[te][xv]) if sweep[te].get(xv) else np.nan for xv in xs]
        stds = [np.std(sweep[te][xv]) if sweep[te].get(xv) else 0.0 for xv in xs]
        ax.errorbar(xs, means, yerr=stds, marker="o", capsize=3)
        ax.set_xlabel("Minimum component area dropped (m²)")
        ax.set_ylabel("IoU @ 0.5")
        ax.set_title(f"{te} — IoU vs minimum-area threshold (mean±std over 9 models)")
        ax.grid(alpha=0.3); fig.tight_layout()
        fig.savefig(FIGS / f"min_area_{te}.png", dpi=130); plt.close(fig)


def main():
    from factor_exp.common import load_models  # noqa: E402

    cols = ["train", "seed", "test", "row_type", "bin_label", "min_area_m2", "n_tiles",
            "found", "total", "recall", "precision", "iou", "iou_delta_pp", "delta_ci_95pp"]
    rows = []
    for rec in load_models():
        tr, seed = rec["train_set"], rec["seed"]
        for te in ("whu", "inria", "mass"):
            p = CACHE / f"{tr}_s{seed}_{te}.npz"
            if not p.exists():
                print(f"[SKIP] {tr}_s{seed}_{te}: prob cache missing (run Test 1 first)", flush=True)
                continue
            z = np.load(p, allow_pickle=False)
            rows.extend(process_pair(rec, te, z))

    with open(RESULTS, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=cols)
        w.writeheader(); w.writerows(rows)
    print(f"wrote {RESULTS} ({len(rows)} rows)", flush=True)

    if not rows:
        raise SystemExit("size_bin_results.csv is empty — Test 1 cache missing")
    make_figures(rows)
    print(f"wrote {FIGS}/recall_*.png and {FIGS}/min_area_*.png", flush=True)


if __name__ == "__main__":
    main()
