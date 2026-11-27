#!/usr/bin/env python3
"""Build one comprehensive transfer table: every trained config x every test set.

Reads runs/**/{config.json,results.json}. No inference, no retraining.
"""
from __future__ import annotations

import csv
import json
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
RUNS = REPO / "runs"
OUT = REPO / "training" / "all_transfer_matrix.csv"
TESTS = ("whu", "inria", "mass")

COLS = ["run_id", "experiment", "phase", "train_set", "arch", "loss", "optimizer",
        "lr", "weight_decay", "seed", "test_whu", "test_inria", "test_mass",
        "in_domain_iou", "rtd_whu_pct", "rtd_inria_pct", "rtd_mass_pct", "status"]


def group_for(rel):
    parts = rel.split("/")
    folder = parts[0]
    name = parts[-1]
    if folder in ("baseline", "seeds", "equal_budget", "subset"):
        return "m4", folder
    if folder == "optional":
        if name.startswith("VARIANT"):
            return "optional", "resnet34_variant"
        if name.startswith("FOCALFIX"):
            return "optional", "focal_dice_fixed"
        if name.startswith("FOCAL"):
            return "optional", "focal_dice_INVALID"
        return "optional", "other"
    if folder == "hpo":
        if name.startswith("phase1_"):
            return "m4hpo", "lr_sweep"
        if name.startswith("phase2_"):
            return "m4hpo", "wd_sgd"
        if name.startswith("phase3_"):
            return "m4hpo", "seed_retrain"
        if name.startswith("extra_"):
            return "m4hpo", "extra_sgd3e4"
        return "m4hpo", "other"
    return folder, "other"


def main():
    rows = []
    for results in sorted(RUNS.rglob("results.json")):
        d = results.parent
        cfg_path = d / "config.json"
        if not cfg_path.exists() or d.name.startswith("DRY_") or "dryrun" in d.name:
            continue
        cfg = json.loads(cfg_path.read_text())
        res = json.loads(results.read_text())
        tr = cfg.get("train_set") or res.get("train_set")
        if tr not in TESTS or "test" not in res:
            continue
        rel = str(d.relative_to(RUNS)).replace("\\", "/")
        exp, phase = group_for(rel)
        ious = {t: float(res["test"][t]["iou"]) for t in TESTS}
        in_dom = ious[tr]
        rtd = {t: 0.0 if t == tr else (in_dom - ious[t]) / in_dom * 100 for t in TESTS}
        status = "INVALID (loss bug)" if "INVALID" in phase else "DONE"
        rows.append({
            "run_id": rel, "experiment": exp, "phase": phase, "train_set": tr,
            "arch": cfg.get("arch", "unet"), "loss": cfg.get("loss", "bce_dice"),
            "optimizer": cfg.get("optimizer", "adamw"), "lr": cfg.get("lr", ""),
            "weight_decay": cfg.get("weight_decay", ""), "seed": cfg.get("seed", ""),
            "test_whu": f"{ious['whu']:.4f}", "test_inria": f"{ious['inria']:.4f}",
            "test_mass": f"{ious['mass']:.4f}", "in_domain_iou": f"{in_dom:.4f}",
            "rtd_whu_pct": f"{rtd['whu']:.2f}", "rtd_inria_pct": f"{rtd['inria']:.2f}",
            "rtd_mass_pct": f"{rtd['mass']:.2f}", "status": status,
        })
    # Runs stopped before test evaluation: include them with explicit blank scores.
    seen = {r["run_id"] for r in rows}
    for cfg_path in sorted(RUNS.rglob("config.json")):
        d = cfg_path.parent
        rel = str(d.relative_to(RUNS)).replace("\\", "/")
        if rel in seen or d.name.startswith("DRY_") or "dryrun" in rel or "phase0_" in rel:
            continue
        cfg = json.loads(cfg_path.read_text())
        if cfg.get("train_set") not in TESTS:
            continue
        exp, phase = group_for(rel)
        rows.append({
            "run_id": rel, "experiment": exp, "phase": phase, "train_set": cfg["train_set"],
            "arch": cfg.get("arch", "unet"), "loss": cfg.get("loss", "bce_dice"),
            "optimizer": cfg.get("optimizer", "adamw"), "lr": cfg.get("lr", ""),
            "weight_decay": cfg.get("weight_decay", ""), "seed": cfg.get("seed", ""),
            "test_whu": "", "test_inria": "", "test_mass": "", "in_domain_iou": "",
            "rtd_whu_pct": "", "rtd_inria_pct": "", "rtd_mass_pct": "",
            "status": "STOPPED at epoch 40 — no test evaluation",
        })
    with open(OUT, "w", newline="") as f:
        w = csv.DictWriter(f, COLS); w.writeheader(); w.writerows(rows)
    lines = ["# All trained configurations x all test sets", "",
             "Every completed run with a results.json. Rows are trained models, columns are",
             "test datasets. RTD = percentage of the model's own in-domain test IoU lost on",
             "another dataset. Models marked INVALID used the buggy focal loss and are kept",
             "only for traceability.", "",
             "| run | experiment | train | arch/loss/opt | lr / wd | seed | WHU | Inria | Mass | RTD→WHU | RTD→Inria | RTD→Mass | status |",
             "|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for r in rows:
        lines.append("| " + " | ".join([r["run_id"], r["experiment"], r["train_set"],
              f"{r['arch']}/{r['loss']}/{r['optimizer']}", f"{r['lr']} / {r['weight_decay']}",
              str(r["seed"]), r["test_whu"], r["test_inria"], r["test_mass"],
              r["rtd_whu_pct"], r["rtd_inria_pct"], r["rtd_mass_pct"], r["status"]]) + " |")
    (OUT.with_suffix(".md")).write_text("\n".join(lines) + "\n")
    print(f"wrote {OUT.name} and {OUT.with_suffix('.md').name}: {len(rows)} runs")


if __name__ == "__main__":
    main()
