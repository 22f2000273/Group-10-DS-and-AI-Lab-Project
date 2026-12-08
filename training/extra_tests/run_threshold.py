#!/usr/bin/env python3
"""TEST 1 — threshold sweep on cached probability maps (no training).

For each of the 9 HPO-winner models x 3 test sets (27 pairs):
  * run one frozen eval()-mode forward pass over the test set and cache the
    sigmoid probabilities (float32) plus masks / names / source clusters,
  * sweep decision thresholds 0.10..0.90 step 0.05, recording tile-level
    TP/FP/FN (for bootstrap CIs) and IoU/precision/recall per threshold,
  * pick the IoU-maximising threshold and the paired-bootstrap CI of the IoU
    delta vs threshold 0.5, and write one IoU-vs-threshold figure per pair.

GATE: the seed-42 iou_05 column must reproduce the identity matrix to 4
decimals; otherwise the script exits non-zero so later tests are not trusted.
"""
from __future__ import annotations

import csv
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from torch.utils.data import DataLoader

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT.parent), str(ROOT)]

from factor_exp.common import load_model, load_models  # noqa: E402
from factor_exp.config import DATA  # noqa: E402
from factor_exp.metrics_ext import iou_from_counts, paired_delta_ci  # noqa: E402
from factor_exp.runner import cluster_map  # noqa: E402
from src.data.dataset import TileDataset  # noqa: E402

OUT = ROOT / "training" / "extra_tests"
CACHE = OUT / "prob_cache"
TILES = OUT / "per_tile" / "threshold"
FIGS = OUT / "figures" / "threshold"
THRS = [round(0.10 + 0.05 * i, 2) for i in range(17)]
for d in (CACHE, TILES, FIGS):
    d.mkdir(parents=True, exist_ok=True)

# Reference identity matrix (plain IoU @ 0.5) for the 9 seed-42 pairs.
EXPECTED_05 = {
    ("whu", "whu"): 0.8783, ("whu", "inria"): 0.4022, ("whu", "mass"): 0.3698,
    ("inria", "whu"): 0.7313, ("inria", "inria"): 0.7394, ("inria", "mass"): 0.3083,
    ("mass", "whu"): 0.5670, ("mass", "inria"): 0.1952, ("mass", "mass"): 0.6866,
}


def sigmoid_np(logits):
    x = logits.cpu().numpy().astype(np.float32)
    x = np.clip(x, -60.0, 60.0)  # avoid exp overflow; sigmoid is 0/1 there anyway
    # Store float32: float16 rounding shifts borderline IoU values in the 4th
    # decimal and breaks the seed-42 identity gate (e.g. 0.4022 -> 0.4021).
    return (1 / (1 + np.exp(-x))).astype(np.float32)


def cached_probs(rec, te):
    """Return (probs, masks, names, clusters); compute + cache on first use."""
    name = f"{rec['train_set']}_s{rec['seed']}_{te}"
    p = CACHE / f"{name}.npz"
    if p.exists():
        z = np.load(p, allow_pickle=False)
        if z["probs"].dtype == np.float32:  # ignore stale float16 caches
            return z["probs"], z["masks"], z["names"], z["clusters"]

    model = load_model(rec)
    model.eval()  # CRITICAL: load_model() leaves the net in train() mode; BN must use running stats
    torch.backends.cudnn.benchmark = True  # match factor_exp.runner.evaluate_condition
    dev = next(model.parameters()).device
    ds = TileDataset(DATA, te, "test")
    ld = DataLoader(ds, batch_size=8, shuffle=False, num_workers=0)
    cmap = cluster_map()
    probs, masks, names, clusters = [], [], [], []
    with torch.no_grad():
        for b in ld:
            probs.append(sigmoid_np(model(b["image"].to(dev))))
            masks.append(b["mask"].to(torch.uint8).numpy())
            names.extend(b["name"])
            clusters.extend(cmap.get(n, n) for n in b["name"])
    P = np.concatenate(probs)
    M = np.concatenate(masks)
    np.savez(p, probs=P, masks=M, names=np.array(names), clusters=np.array(clusters))
    del model
    return P, M, names, clusters


def ap_hist(P, M, bins=1000):
    """Average precision from score histograms (memory-safe on 600M pixels)."""
    pos = np.zeros(bins, dtype=np.int64)
    neg = np.zeros(bins, dtype=np.int64)
    for i in range(P.shape[0]):
        p = P[i, 0].astype(np.float32).ravel()
        g = M[i, 0].astype(bool).ravel()
        pos += np.histogram(p[g], bins=bins, range=(0, 1))[0]
        neg += np.histogram(p[~g], bins=bins, range=(0, 1))[0]
    tot_pos = int(pos.sum())
    if tot_pos == 0:
        return 0.0
    tp = np.cumsum(pos[::-1])
    fp = np.cumsum(neg[::-1])
    prec = tp / np.maximum(tp + fp, 1)
    rec = tp / tot_pos
    return float(np.sum(np.diff(np.concatenate([[0.0], rec])) * prec))


def run_gate(rows):
    got = {(r[0], r[2]): float(r[3]) for r in rows if int(r[1]) == 42}
    bad = [(tr, te, got[(tr, te)], exp) for (tr, te), exp in EXPECTED_05.items()
           if round(got[(tr, te)], 4) != exp]
    print("[GATE] seed-42 iou_05 vs identity matrix:", flush=True)
    for (tr, te), exp in EXPECTED_05.items():
        g = got[(tr, te)]
        print(f"  {tr:5s}->{te:5s}: {g:.10f} (expected {exp:.4f}) "
              f"{'OK' if round(g, 4) == exp else 'FAIL'}", flush=True)
    if bad:
        raise SystemExit(f"GATE FAILED — {len(bad)} seed-42 pair(s) do not match the identity matrix: {bad}")
    print("[GATE] PASSED — 9/9 seed-42 pairs match at 4 decimals", flush=True)


def main():
    cols = ["train", "seed", "test", "iou_05", "best_threshold", "best_iou",
            "delta_best_vs_05_pp", "delta_ci_95pp", "ap", "precision_05", "recall_05",
            "precision_best", "recall_best", "n_tiles"]
    rows = []
    for rec in load_models():
        tr, seed = rec["train_set"], rec["seed"]
        for te in ("whu", "inria", "mass"):
            P, M, names, clusters = cached_probs(rec, te)
            name = f"{tr}_s{seed}_{te}"
            print(f"[THRESHOLD] {name}: cached {P.shape[0]} tiles", flush=True)

            per_t, per_f, per_n = {}, {}, {}
            ap = ap_hist(P, M)
            ious = []
            gt = M.astype(bool)
            for t in THRS:
                pred = P > t
                tp = (pred & gt).sum((1, 2, 3), dtype=np.int64)
                fp = (pred & ~gt).sum((1, 2, 3), dtype=np.int64)
                fn = (~pred & gt).sum((1, 2, 3), dtype=np.int64)
                np.savez(TILES / f"{name}_t{t:.2f}.npz", tp=tp, fp=fp, fn=fn,
                         clusters=np.array(clusters))
                per_t[t], per_f[t], per_n[t] = tp, fp, fn
                ious.append(iou_from_counts(int(tp.sum()), int(fp.sum()), int(fn.sum())))

            bi = int(np.argmax(ious))
            bt = THRS[bi]

            def pr(t):
                tp, fp, fn = int(per_t[t].sum()), int(per_f[t].sum()), int(per_n[t].sum())
                return tp / max(tp + fp, 1), tp / max(tp + fn, 1)

            p05, r05 = pr(0.5)
            pb, rb = pr(bt)
            lo, hi = paired_delta_ci((per_t[bt], per_f[bt], per_n[bt]),
                                     (per_t[0.5], per_f[0.5], per_n[0.5]),
                                     np.array(clusters), B=1000, seed=0)
            rows.append([tr, seed, te, f"{ious[THRS.index(0.5)]:.4f}", f"{bt:.2f}",
                         f"{ious[bi]:.4f}", f"{100 * (ious[bi] - ious[THRS.index(0.5)]):+.2f}",
                         f"[{100 * lo:+.2f}, {100 * hi:+.2f}] pp", f"{ap:.4f}",
                         f"{p05:.4f}", f"{r05:.4f}", f"{pb:.4f}", f"{rb:.4f}", len(names)])

            fig, ax = plt.subplots(figsize=(5, 3.4))
            ax.plot(THRS, ious, marker="o", ms=3)
            ax.axvline(0.5, color="gray", ls="--", label="0.5")
            ax.axvline(bt, color="red", ls="--", label=f"best {bt:.2f}")
            ax.set_xlabel("Decision threshold")
            ax.set_ylabel("IoU")
            ax.set_title(f"{name} — IoU vs threshold")
            ax.grid(alpha=0.3)
            ax.legend(fontsize=7)
            fig.tight_layout()
            fig.savefig(FIGS / f"{name}.png", dpi=130)
            plt.close(fig)

    p = OUT / "threshold_results.csv"
    with open(p, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(cols)
        w.writerows(rows)
    print(f"wrote {p} ({len(rows)} pairs), {len(list(FIGS.glob('*.png')))} curve figures", flush=True)

    run_gate(rows)


if __name__ == "__main__":
    main()
