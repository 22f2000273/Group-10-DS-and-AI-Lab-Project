#!/usr/bin/env python3
"""Combined training curves: M4 (all seeds/settings) + M4 HPO (LR/wd/SGD/seeds)."""
from __future__ import annotations

import csv
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

REPO = Path(__file__).resolve().parents[2]
OUT = REPO / "training" / "figures"
RUNS = REPO / "runs"
DS = ("mass", "whu", "inria")


def load(p):
    rows = list(csv.DictReader(open(p)))
    return ([int(r["epoch"]) for r in rows],
            [float(r["val_iou"]) for r in rows],
            [float(r["train_loss"]) for r in rows],
            [float(r["val_loss"]) for r in rows])


def panels(name, title, series_by_ds, ylabel="Validation IoU", ylim=(0, 1), loss=False):
    fig, axes = plt.subplots(1, 3, figsize=(14, 4), sharey=(ylim == (0, 1)))
    for ax, ds in zip(axes, DS):
        for label, path, key in series_by_ds.get(ds, []):
            if not Path(path).exists():
                continue
            e, vi, tl, vl = load(path)
            ys = (tl if key == "train" else vl if key == "val" else vi)
            ax.plot(e, ys, label=label, lw=1.2)
        ax.set_xlabel("Epoch"); ax.set_title(ds.upper())
        ax.grid(alpha=0.3)
        if ylim: ax.set_ylim(*ylim)
        if len(ax.lines) and ax.get_legend_handles_labels()[0]:
            ax.legend(fontsize=6)
    axes[0].set_ylabel(ylabel)
    fig.suptitle(title, fontsize=11)
    fig.tight_layout()
    fig.savefig(OUT / name, dpi=140)
    plt.close(fig)


def hp(run, file="log.csv"):
    return RUNS / "hpo" / run / file


m4 = {ds: [] for ds in DS}
for ds in DS:
    m4[ds].append((f"seed42", RUNS / "baseline" / f"unet_{ds}_seed42" / "log.csv", "iou"))
    for s in (43, 44):
        m4[ds].append((f"seed{s}", RUNS / "seeds" / f"unet_{ds}_seed{s}" / "log.csv", "iou"))
    m4[ds].append(("equal-budget", RUNS / "equal_budget" / f"unet_{ds}_steps3450" / "log.csv", "iou"))
    for s in (1, 2, 3):
        m4[ds].append((f"subset s{s}", RUNS / "subset" / f"unet_{ds}_subset548_s{s}" / "log.csv", "iou"))
panels("combined_m4_all_runs.png", "M4 — validation IoU of every trained run (no smoothing)", m4)

lr = {ds: [("lr 3e-4", hp(f"phase1_{ds}_lr3e4"), "iou"),
           ("lr 3e-3", hp(f"phase1_{ds}_lr3e3"), "iou"),
           ("baseline lr 1e-3", RUNS / "baseline" / f"unet_{ds}_seed42" / "log.csv", "iou")] for ds in DS}
panels("combined_m4hpo_lr.png", "M4 HPO — learning-rate sweep vs baseline (validation IoU)", lr)

reg = {ds: [("baseline lr 3e-4", hp(f"phase1_{ds}_lr3e4"), "iou"),
            ("wd 1e-2", hp(f"phase2_{ds}_wd1e2"), "iou"),
            ("SGD 1e-2", hp(f"phase2_{ds}_sgd"), "iou")] for ds in DS}
panels("combined_m4hpo_wd_sgd.png", "M4 HPO — weight decay and optimizer (validation IoU)", reg)

selected = {"mass": "lr3e4", "whu": "lr3e4", "inria": "sgd"}
seeds = {ds: [("seed 42 (selected)", hp(f"phase1_{ds}_{tag}") if tag == "lr3e4" else hp(f"phase2_{ds}_sgd"), "iou"),
              ("seed 43", hp(f"phase3_{ds}_seed43"), "iou"),
              ("seed 44", hp(f"phase3_{ds}_seed44"), "iou")] for ds, tag in selected.items()}
panels("combined_m4hpo_seeds.png", "M4 HPO — selected configuration across seeds 42/43/44", seeds)

loss = {ds: [("train loss", hp(f"phase1_{ds}_lr3e4") if ds != "inria" else hp("phase2_inria_sgd"), "train"),
             ("validation loss (BCE+Dice)", hp(f"phase1_{ds}_lr3e4") if ds != "inria" else hp("phase2_inria_sgd"), "val")]
        for ds in DS}
panels("combined_m4hpo_loss.png", "M4 HPO — training/validation loss of selected configuration",
       loss, ylabel="Loss", ylim=None)

print("combined figures:", sorted(p.name for p in OUT.glob("combined_*.png")))
