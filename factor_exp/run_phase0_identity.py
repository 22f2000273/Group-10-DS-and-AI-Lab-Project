#!/usr/bin/env python3
"""PHASE 0 — identity control: new runner vs M4 results.json (full test sets)."""
from __future__ import annotations

import sys
from pathlib import Path

from factor_exp.common import load_model, load_models, reference_iou, write_findings
from factor_exp.config import OUT
from factor_exp.metrics_ext import iou_from_counts
from factor_exp.runner import evaluate_condition, write_row

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))


def rtd(matrix):
    out = []
    for i, row in enumerate(matrix):
        r = []
        for j, v in enumerate(row):
            r.append(0.0 if i == j else (matrix[i][i] - v) / matrix[i][i] * 100)
        out.append(r)
    return out


def main():
    models = load_models()
    order, matrix, rows, bad = [], [], [], []
    for rec in models:
        model = load_model(rec)
        m = {}
        for test in ("whu", "inria", "mass"):
            npz = str(OUT / "per_tile" / "phase0" / f"{rec['train_set']}_s{rec['seed']}_{test}.npz")
            metrics, _ = evaluate_condition(model, test, cache_npz=npz)
            ref = reference_iou(rec, test)
            diff = abs(metrics["iou"] - ref)
            ok = diff <= 1e-6
            print(f"{rec['train_set']} s{rec['seed']} -> {test}: runner {metrics['iou']:.10f} "
                  f"ref {ref:.10f} diff {diff:.2e} {'OK' if ok else 'FAIL'}")
            write_row(OUT / "tables" / "identity_rows.csv", rec["train_set"], rec["seed"],
                      test, "identity", "identity", "none", 0, metrics, False, npz)
            m[test] = metrics["iou"]
            if not ok:
                bad.append((rec["train_set"], rec["seed"], test, metrics["iou"], ref))
                print(f"STOP: mismatch {bad[-1]}")
        if rec["seed"] == 42:
            order.append(rec["train_set"])
            matrix.append([m[t] for t in ("whu", "inria", "mass")])
        del model

    import csv
    with open(OUT / "matrix_iou_identity.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["train\\test", "whu", "inria", "mass"])
        for name, row in zip(order, matrix):
            w.writerow([name] + [f"{v:.10f}" for v in row])
    with open(OUT / "matrix_rtd_identity.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["train\\test", "whu", "inria", "mass"])
        for name, row in zip(order, rtd(matrix)):
            w.writerow([name] + [f"{v:.4f}" for v in row])
    lines = ["PHASE 0 — identity control (new runner vs each selected M4-HPO model's results.json, full test sets)", "",
             "Tolerance: |runner_iou - results.json_iou| <= 1e-6."]
    for rec in models:
        lines.append(f"  model={rec['train_set']} seed={rec['seed']}: checked 3 test sets")
    lines += ["", f"Mismatches: {len(bad)}"] + [f"  {b}" for b in bad]
    lines += ["", "Identity IoU matrix (seed 42):"]
    for name, row in zip(order, matrix):
        lines.append(f"  {name}: " + ", ".join(f"{v:.10f}" for v in row))
    lines.append("RTD % matrix written to matrix_rtd_identity.csv. Sensitivity to an intervention, "
                 "not proof of cause.")
    write_findings("phase0_identity.txt", lines)
    if bad:
        raise SystemExit(2)


if __name__ == "__main__":
    main()
