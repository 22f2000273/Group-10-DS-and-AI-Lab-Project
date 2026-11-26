#!/usr/bin/env python3
"""M4 HPO Phase 2 — weight decay + optimizer, using each dataset's LR* from Phase 1."""
from __future__ import annotations

import csv
import json
import re
import subprocess
import sys
import time
from pathlib import Path

REPO = Path("/home/bcilab/DSAI/repo")
ROOT = REPO / "M4_HPO"
RUNS = ROOT / "runs" / "hpo"
SUMMARY = ROOT / "training" / "hpo" / "hpo_summary.csv"
DATA = "/home/bcilab/DSAI/data_view"
BASELINE = {"whu": (0.8851, 39, "1e-3"), "inria": (0.7293, 44, "1e-3"), "mass": (0.6569, 43, "1e-3")}


def best_from_log(out):
    rows = list(csv.DictReader(open(out / "log.csv")))
    b = max(rows, key=lambda r: float(r["val_iou"]))
    cfg = json.loads((out / "config.json").read_text())
    return int(b["epoch"]), float(b["val_iou"]), int(cfg.get("steps_completed", 0))


def append(row):
    with open(SUMMARY, "a", newline="") as f:
        csv.writer(f).writerow(row)


def train(ds, tag, lr, opt, wd, out, seed=42, resume=False):
    cmd = [sys.executable, "src/evaluation/train.py", "--data_root", DATA,
           "--train_set", ds, "--out", str(out), "--arch", "unet", "--seed", str(seed),
           "--epochs", "50", "--batch_size", "8", "--lr", lr, "--optimizer", opt,
           "--weight_decay", wd, "--scheduler", "cosine", "--patience", "10",
           "--loss", "bce_dice"]
    if resume:
        cmd += ["--resume", str(out / "last.pt")]
    with open(RUNS / f"phase2_{ds}_{tag}_seed{seed}.log", "a" if resume else "w") as log:
        t0 = time.time()
        rc = subprocess.run(cmd, cwd=REPO, stdout=log, stderr=subprocess.STDOUT).returncode
    return rc, (time.time() - t0) / 60


def phases1_vals():
    out = {}
    with open(SUMMARY) as f:
        for r in csv.DictReader(f):
            if r["phase"] == "phase1_lr" and r["status"].startswith("DONE"):
                out[(r["dataset"], r["lr"])] = float(r["best_val_iou"])
    return out


def main():
    txt = (ROOT / "training" / "hpo" / "phase1_lr.txt").read_text()
    lr_star = {}
    for ds in ("whu", "inria", "mass"):
        m = re.search(rf"Best learning rate for {ds} by validation IoU: \*\*(\S+)\*\*", txt)
        if not m:
            raise SystemExit(f"LR* not found for {ds}")
        lr_star[ds] = m.group(1)
    print("LR* per dataset:", lr_star, flush=True)
    p1 = phases1_vals()
    results = {}
    for phase_tag, opt, lr_of, wd in (("wd1e2", "adamw", lambda ds: lr_star[ds], "1e-2"),
                                      ("sgd", "sgd", lambda ds: "1e-2", "1e-4")):
        for ds in ("mass", "whu", "inria"):
            lr = lr_of(ds)
            out = RUNS / f"phase2_{ds}_{phase_tag}"
            existing = [r for r in csv.DictReader(open(SUMMARY))
                        if r["dataset"] == ds and r["phase"] == "phase2"
                        and r["status"].startswith("DONE") and r["optimizer"] == opt
                        and r["lr"] == lr and r["weight_decay"] == wd]
            if existing:
                r = existing[-1]
                results[(ds, phase_tag)] = (int(r["best_epoch"]), float(r["best_val_iou"]),
                                            opt, lr, wd)
                print(f"[SKIP] {ds} {phase_tag} — already DONE (val {r['best_val_iou']})", flush=True)
                continue
            print(f"[START] {ds} {phase_tag} lr={lr}", flush=True)
            rc, mins = train(ds, phase_tag, lr, opt, wd, out)
            if rc != 0:
                append([ds, "phase2", opt, lr, wd, 42, "", "", "", f"{mins:.1f}", str(out), "crashed"])
                rc, mins = train(ds, phase_tag, lr, opt, wd, out, resume=True)
            if rc == 0:
                ep, val, steps = best_from_log(out)
                status = "DONE" if (out / "log.csv").exists() else "crashed"
                append([ds, "phase2", opt, lr, wd, 42, ep, f"{val:.4f}", steps,
                        f"{mins:.1f}", str(out), status])
                results[(ds, phase_tag)] = (ep, val, opt, lr, wd)
                print(f"[DONE] {ds} {phase_tag}: best_ep={ep} val={val:.4f} ({mins:.1f} min)", flush=True)
            else:
                print(f"[FAILED] {ds} {phase_tag}", flush=True)

    lines = ["PHASE 2 — regularisation and optimizer (seed 42)", "",
             "SGD uses the standard recipe (lr 1e-2, momentum 0.9, wd 1e-4), intentionally",
             "not tied to LR*: SGD at AdamW learning rates is not a fair optimizer test.",
             "Selection by best validation IoU ONLY; test scores never used.", ""]
    for ds in ("mass", "whu", "inria"):
        lines += [f"## {ds}", "", "| configuration | optimizer | lr | wd | best epoch | best val IoU |",
                  "|---|---|---|---|---|---|",
                  f"| baseline (reference) | adamw | 1e-3 | 1e-4 | {BASELINE[ds][1]} | {BASELINE[ds][0]:.4f} |"]
        for lr in ("3e-4", "3e-3"):
            if (ds, lr) in p1:
                lines.append(f"| phase1 lr{lr} | adamw | {lr} | 1e-4 | — | {p1[(ds, lr)]:.4f} |")
        for tag in ("wd1e2", "sgd"):
            if (ds, tag) in results:
                ep, val, opt, lr, wd = results[(ds, tag)]
                lines.append(f"| phase2 {tag} | {opt} | {lr} | {wd} | {ep} | {val:.4f} |")
        cands = {f"baseline 1e-3": BASELINE[ds][0],
                 **{f"lr{lr}": v for (d, lr), v in p1.items() if d == ds},
                 **{tag: v[1] for (d, tag), v in results.items() if d == ds}}
        best = max(cands, key=cands.get)
        lines += ["", f"Current best configuration for {ds} by validation IoU: **{best}** "
                      f"(val IoU {cands[best]:.4f}).", ""]
    lines += ["STOP — awaiting the word for Phase 3.", ""]
    (ROOT / "training" / "hpo" / "phase2_reg_opt.txt").write_text("\n".join(lines))
    print("PHASE2_COMPLETE", flush=True)


if __name__ == "__main__":
    main()
