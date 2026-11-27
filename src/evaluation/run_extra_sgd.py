#!/usr/bin/env python3
"""Extra HPO runs: SGD lr 3e-4 (frozen Protocol A settings otherwise)."""
from __future__ import annotations

import csv
import json
import subprocess
import sys
import time
from pathlib import Path

REPO = Path("/home/bcilab/DSAI/repo")
RUNS = REPO / "runs" / "hpo"
DATA = "/home/bcilab/DSAI/data_view"


def main():
    for ds in ("mass", "whu", "inria"):
        out = RUNS / f"extra_sgd3e4_{ds}"
        cmd = [sys.executable, "src/evaluation/train.py", "--data_root", DATA,
               "--train_set", ds, "--out", str(out), "--arch", "unet", "--seed", "42",
               "--epochs", "50", "--batch_size", "8", "--lr", "3e-4", "--optimizer", "sgd",
               "--weight_decay", "1e-4", "--scheduler", "cosine", "--patience", "10",
               "--loss", "bce_dice"]
        print(f"[START] {ds} sgd lr=3e-4", flush=True)
        with open(RUNS / f"extra_sgd3e4_{ds}.log", "w") as log:
            t0 = time.time()
            rc = subprocess.run(cmd, cwd=REPO, stdout=log, stderr=subprocess.STDOUT).returncode
        mins = (time.time() - t0) / 60
        if rc == 0:
            rows = list(csv.DictReader(open(out / "log.csv")))
            b = max(rows, key=lambda r: float(r["val_iou"]))
            cfg = json.loads((out / "config.json").read_text())
            print(f"[DONE] {ds}: best_ep={b['epoch']} val={float(b['val_iou']):.4f} "
                  f"steps={cfg['steps_completed']} ({mins:.1f} min)", flush=True)
        else:
            print(f"[CRASHED] {ds} rc={rc} ({mins:.1f} min)", flush=True)
    print("EXTRA_SGD_COMPLETE", flush=True)


if __name__ == "__main__":
    main()
