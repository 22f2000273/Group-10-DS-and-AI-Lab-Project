#!/usr/bin/env python3
"""M4 HPO Phase 3 — selection, seed retraining, optimised transfer matrix, comparison."""
from __future__ import annotations

import csv
import json
import shutil
import subprocess
import sys
import time
from pathlib import Path

REPO = Path("/home/bcilab/DSAI/repo")
ROOT = REPO / "M4_HPO"
RUNS = ROOT / "runs" / "hpo"
HPO = ROOT / "training" / "hpo"
SUMMARY = HPO / "hpo_summary.csv"
DATA = "/home/bcilab/DSAI/data_view"
BASELINE_VAL = {"whu": 0.8851, "inria": 0.7293, "mass": 0.6569}
BASELINE_RUN = {"whu": "runs/baseline/unet_whu_seed42", "inria": "runs/baseline/unet_inria_seed42",
                "mass": "runs/baseline/unet_mass_seed42"}


def best_from_log(out):
    rows = list(csv.DictReader(open(out / "log.csv")))
    b = max(rows, key=lambda r: float(r["val_iou"]))
    cfg = json.loads((out / "config.json").read_text())
    return int(b["epoch"]), float(b["val_iou"]), int(cfg.get("steps_completed", 0))


def append(row):
    with open(SUMMARY, "a", newline="") as f:
        csv.writer(f).writerow(row)


def train(ds, tag, lr, opt, wd, out, seed, resume=False):
    cmd = [sys.executable, "src/evaluation/train.py", "--data_root", DATA,
           "--train_set", ds, "--out", str(out), "--arch", "unet", "--seed", str(seed),
           "--epochs", "50", "--batch_size", "8", "--lr", lr, "--optimizer", opt,
           "--weight_decay", wd, "--scheduler", "cosine", "--patience", "10", "--loss", "bce_dice"]
    if resume:
        cmd += ["--resume", str(out / "last.pt")]
    with open(RUNS / f"phase3_{ds}_{tag}_seed{seed}.log", "a" if resume else "w") as log:
        t0 = time.time()
        rc = subprocess.run(cmd, cwd=REPO, stdout=log, stderr=subprocess.STDOUT).returncode
    return rc, (time.time() - t0) / 60


def read_matrix(path):
    out = {}
    with open(path) as f:
        for r in csv.reader(f):
            if len(r) >= 4:
                try:
                    out[r[0]] = [float(x) for x in r[1:4]]
                except ValueError:
                    continue
    return out


def main():
    rows = list(csv.DictReader(open(SUMMARY)))
    selected = {}
    lines = ["PHASE 3 — selection, retraining, optimised matrix", "",
             "Selection by best validation IoU (seed-42 runs) ONLY; test scores were",
             "recorded but never used to choose.", ""]
    for ds in ("mass", "whu", "inria"):
        cands = [("baseline", BASELINE_VAL[ds], 0.0)]
        for r in rows:
            if r["dataset"] == ds and r["seed"] == "42" and r["status"].startswith("DONE"):
                try:
                    cands.append((f"{r['phase']}:{r['optimizer']} lr={r['lr']} wd={r['weight_decay']} "
                                  f"({r['run_folder'].split('/')[-1]})", float(r["best_val_iou"]), 0.0))
                except ValueError:
                    pass
        cands.sort(key=lambda x: -x[1])
        best = cands[0]
        runner_up = cands[1] if len(cands) > 1 else ("n/a", 0.0, 0.0)
        selected[ds] = best
        lines += [f"## {ds}", f"Selected: {best[0]} — best val IoU {best[1]:.4f}",
                  f"Runner-up: {runner_up[0]} — {runner_up[1]:.4f} (gap {best[1] - runner_up[1]:+.4f}).", ""]

        if best[0] != "baseline":
            cfg = None
            for r in rows:
                if ds in r["run_folder"] and r["seed"] == "42" and r["status"].startswith("DONE") \
                   and best[0].split("(")[-1][:-1] == r["run_folder"].split("/")[-1]:
                    cfg = r; break
            if cfg is None:
                lines.append("WARNING: seed-42 config row not found; cannot retrain seeds 43/44.")
                continue
            for seed in (43, 44):
                out = RUNS / f"phase3_{ds}_seed{seed}"
                already = [r for r in rows if r["dataset"] == ds and r["phase"] == "phase3"
                           and r["seed"] == str(seed) and r["status"].startswith("DONE")]
                if already:
                    lines.append(f"Seed {seed} already retrained (val IoU {already[-1]['best_val_iou']}) — skipped.")
                    continue
                rc, mins = train(ds, f"seed{seed}", cfg["lr"], cfg["optimizer"],
                                 cfg["weight_decay"], out, seed)
                if rc != 0:
                    append([ds, "phase3", cfg["optimizer"], cfg["lr"], cfg["weight_decay"], seed,
                            "", "", "", f"{mins:.1f}", str(out), "crashed"])
                    rc, mins = train(ds, f"seed{seed}", cfg["lr"], cfg["optimizer"],
                                     cfg["weight_decay"], out, seed, resume=True)
                if rc == 0:
                    ep, val, steps = best_from_log(out)
                    append([ds, "phase3", cfg["optimizer"], cfg["lr"], cfg["weight_decay"], seed,
                            ep, f"{val:.4f}", steps, f"{mins:.1f}", str(out), "DONE"])
                    lines.append(f"Retrained {ds} seed {seed}: best val IoU {val:.4f} (ep {ep}).")
                else:
                    lines.append(f"Retraining {ds} seed {seed} FAILED after resume.")
        else:
            lines.append("Selected config is the baseline — existing seeds 42/43/44 reused.")
        lines.append("")

    (HPO / "selection.txt").write_text("\n".join(lines) + "\n")
    print("selection written", flush=True)

    # optimised seed-42 matrix from selected runs
    tmp = Path("/tmp/opencode/hpo_matrix")
    if tmp.exists():
        shutil.rmtree(tmp)
    (tmp / "runs").mkdir(parents=True)
    for ds in ("whu", "inria", "mass"):
        name = selected[ds][0].split("(")[-1][:-1] if selected[ds][0] != "baseline" else f"unet_{ds}_seed42"
        src = RUNS / name if selected[ds][0] != "baseline" else REPO / BASELINE_RUN[ds]
        (tmp / "runs" / f"unet_{ds}_seed42").symlink_to(src)
    subprocess.run([sys.executable, "src/evaluation/make_matrix.py", "--runs_dir", str(tmp / "runs"),
                    "--arch", "unet", "--out", str(tmp / "out")], cwd=REPO, check=True)
    shutil.copy(tmp / "out" / "matrix.md", HPO / "matrices" / "optimised_matrix.md")
    shutil.copy(tmp / "out" / "matrix_iou.csv", HPO / "matrices" / "optimised_matrix_iou.csv")
    shutil.copy(tmp / "out" / "matrix_rtd.csv", HPO / "matrices" / "optimised_matrix_rtd.csv")

    orig_iou = read_matrix(REPO / "training" / "matrices" / "baseline_seed42" / "matrix_iou.csv")
    orig_rtd = read_matrix(REPO / "training" / "matrices" / "baseline_seed42" / "matrix_rtd.csv")
    new_iou = read_matrix(HPO / "matrices" / "optimised_matrix_iou.csv")
    new_rtd = read_matrix(HPO / "matrices" / "optimised_matrix_rtd.csv")
    order = ("whu", "inria", "mass")
    comp = ["# Original vs optimised transfer matrices (seed 42)", "",
            "Per-cell IoU change (pp), RTD change (pp), and in-domain change.", "",
            "| train\\test | " + " | ".join(f"{t}: ΔIoU / ΔRTD" for t in order) + " |",
            "|---|---|---|---|"]
    for tr in order:
        cells = []
        for te in order:
            di = 100 * (new_iou[tr][order.index(te)] - orig_iou[tr][order.index(te)])
            dr = new_rtd[tr][order.index(te)] - orig_rtd[tr][order.index(te)]
            cells.append(f"{di:+.2f} / {dr:+.2f}")
        comp.append(f"| {tr} | " + " | ".join(cells) + " |")
    comp += ["", "## In-domain change", ""]
    for ds in order:
        comp.append(f"- {ds}: {100 * (new_iou[ds][order.index(ds)] - orig_iou[ds][order.index(ds)]):+.2f} pp")
    (HPO / "matrices" / "comparison.md").write_text("\n".join(comp) + "\n")

    final = ["PHASE 3 — final comparison (numbers only from the matrices)", "",
             "Every statement below describes what the matrices show; no causes are added.", ""]
    drops = []
    for tr in order:
        for te in order:
            if tr != te:
                dr = new_rtd[tr][order.index(te)] - orig_rtd[tr][order.index(te)]
                di = 100 * (new_iou[tr][order.index(te)] - orig_iou[tr][order.index(te)])
                drops.append((dr, di, tr, te))
    best_drop = max(drops)
    worst = min(drops, key=lambda x: x[1])
    final.append(f"Largest RTD reduction: {best_drop[2]}->{best_drop[3]} ({best_drop[0]:+.2f} pp RTD, "
                 f"IoU {best_drop[1]:+.2f} pp).")
    final.append(f"Worst IoU change on a cross pair: {worst[2]}->{worst[3]} ({worst[1]:+.2f} pp IoU, "
                 f"RTD {worst[0]:+.2f} pp).")
    improved_in = [ds for ds in order if new_iou[ds][order.index(ds)] > orig_iou[ds][order.index(ds)]]
    final.append(f"In-domain improved for: {', '.join(improved_in) if improved_in else 'none'}.")
    easiest_orig = max(((te, sum(orig_iou[tr][order.index(te)] for tr in order if tr != te)) for te in order),
                       key=lambda x: x[1])[0]
    easiest_new = max(((te, sum(new_iou[tr][order.index(te)] for tr in order if tr != te)) for te in order),
                      key=lambda x: x[1])[0]
    final.append(f"Easiest target dataset by summed cross-IoU: original {easiest_orig}, optimised {easiest_new}.")
    final.append("")
    (HPO / "phase3_final.txt").write_text("\n".join(final) + "\n")
    print("PHASE3_COMPLETE\n" + "\n".join(final), flush=True)


if __name__ == "__main__":
    main()
