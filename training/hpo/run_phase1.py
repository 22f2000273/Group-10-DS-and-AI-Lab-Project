#!/usr/bin/env python3
"""M4 HPO Phase 1 — LR sweep. Serial, validation-IoU-only selection."""
from __future__ import annotations

import csv
import json
import subprocess
import sys
import time
from pathlib import Path

REPO = Path("/home/bcilab/DSAI/repo")
ROOT = REPO / "M4_HPO"
RUNS = ROOT / "runs" / "hpo"
SUMMARY = ROOT / "training" / "hpo" / "hpo_summary.csv"
DATA = "/home/bcilab/DSAI/data_view"
BASELINE = {"whu": (0.8851, 39), "inria": (0.7293, 44), "mass": (0.6569, 43)}
ORDER = [("mass", "lr3e4", "3e-4"), ("mass", "lr3e3", "3e-3"),
         ("whu", "lr3e4", "3e-4"), ("whu", "lr3e3", "3e-3"),
         ("inria", "lr3e4", "3e-4"), ("inria", "lr3e3", "3e-3")]


def best_from_log(out):
    rows = list(csv.DictReader(open(out / "log.csv")))
    b = max(rows, key=lambda r: float(r["val_iou"]))
    cfg = json.loads((out / "config.json").read_text())
    return int(b["epoch"]), float(b["val_iou"]), int(cfg.get("steps_completed", 0)), len(rows)


def append(tr, tag, lr, out, ep, val, steps, mins, status):
    with open(SUMMARY, "a", newline="") as f:
        csv.writer(f).writerow([tr, "phase1_lr", "adamw", lr, "1e-4", 42, ep,
                                f"{val:.4f}" if val != "" else "", steps,
                                f"{mins:.1f}", str(out), status])


def train(ds, tag, lr, out, resume=False):
    cmd = [sys.executable, "src/evaluation/train.py", "--data_root", DATA,
           "--train_set", ds, "--out", str(out), "--arch", "unet", "--seed", "42",
           "--epochs", "50", "--batch_size", "8", "--lr", lr, "--optimizer", "adamw",
           "--weight_decay", "1e-4", "--scheduler", "cosine", "--patience", "10",
           "--loss", "bce_dice"]
    if resume:
        cmd += ["--resume", str(out / "last.pt")]
    with open(RUNS / f"phase1_{ds}_{tag}.log", "a" if resume else "w") as log:
        t0 = time.time()
        rc = subprocess.run(cmd, cwd=REPO, stdout=log, stderr=subprocess.STDOUT).returncode
    return rc, (time.time() - t0) / 60


def main():
    results = {}
    for ds, tag, lr in ORDER:
        out = RUNS / f"phase1_{ds}_{tag}"
        print(f"[START] {ds} lr={lr}", flush=True)
        rc, mins = train(ds, tag, lr, out)
        if rc == 0:
            ep, val, steps, _ = best_from_log(out)
            append(ds, tag, lr, out, ep, val, steps, mins, "DONE")
            results[(ds, lr)] = (ep, val)
            print(f"[DONE] {ds} lr={lr} best_ep={ep} val={val:.4f} steps={steps} ({mins:.1f} min)", flush=True)
        else:
            append(ds, tag, lr, out, "", "", "", mins, "crashed")
            print(f"[CRASHED] {ds} lr={lr} rc={rc}; resuming once", flush=True)
            rc, mins2 = train(ds, tag, lr, out, resume=True)
            if rc == 0:
                ep, val, steps, _ = best_from_log(out)
                append(ds, tag, lr, out, ep, val, steps, mins2, "DONE (resumed)")
                results[(ds, lr)] = (ep, val)
                print(f"[RECOVERED] {ds} lr={lr} best_ep={ep} val={val:.4f}", flush=True)
            else:
                print(f"[FAILED AFTER RESUME] {ds} lr={lr}", flush=True)

    lines = ["PHASE 1 — learning-rate sweep (seed 42, AdamW, wd 1e-4)", "",
             "Selection is by best validation IoU (max val_iou in log.csv) ONLY.",
             "results.json test scores are recorded for completeness but never used to choose.", "",]
    for ds in ("mass", "whu", "inria"):
        lines += [f"## {ds}", "", "| lr | best epoch | best val IoU |", "|---|---|---|",
                  f"| 1e-3 (baseline reference) | {BASELINE[ds][1]} | {BASELINE[ds][0]:.4f} |"]
        for lr in ("3e-4", "3e-3"):
            if (ds, lr) in results:
                ep, val = results[(ds, lr)]
                lines.append(f"| {lr} | {ep} | {val:.4f} |")
            else:
                lines.append(f"| {lr} | — | run failed |")
        cands = {**( {"1e-3": BASELINE[ds][0]} ),
                 **{lr: v[1] for (d, lr), v in results.items() if d == ds}}
        best_lr = max(cands, key=cands.get)
        lines += ["", f"Best learning rate for {ds} by validation IoU: **{best_lr}** "
                      f"(val IoU {cands[best_lr]:.4f}).", ""]
    lines += ["STOP — awaiting the word for Phase 2.", ""]
    (ROOT / "training" / "hpo" / "phase1_lr.txt").write_text("\n".join(lines))
    print("PHASE1_COMPLETE", flush=True)


if __name__ == "__main__":
    main()
