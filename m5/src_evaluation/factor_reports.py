#!/usr/bin/env python3
"""Aggregate Phase 2 pair JSONs into per-experiment matrices, CSVs and plots."""
from __future__ import annotations

import csv
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

REPO = Path(__file__).resolve().parents[2]
SENS = REPO / "training" / "factor_sensitivity"
RES = SENS / "results"
CFG = json.loads((REPO / "configs" / "factor_sensitivity.json").read_text())
TRAIN = ("mass", "whu", "inria")
TEST = ("whu", "inria", "mass")
ORDER = {
    "resolution": [l["name"] for l in CFG["resolution"]["levels"]],
    "boundary": [n for n in (lambda c: __import__("src.evaluation.factor_sensitivity", fromlist=["LEVELS"]).LEVELS["boundary"](c))(CFG) if n != "unmodified"],
    "appearance": [l["name"] for l in CFG["appearance"]["levels"]],
}


def load(exp, tr, te):
    return json.loads((RES / f"{exp}_{tr}_{te}.json").read_text())


def main():
    for exp in ("resolution", "boundary", "appearance"):
        levels = ORDER[exp]
        rows = []
        for tr in TRAIN:
            for te in TEST:
                d = load(exp, tr, te)
                for lv, m in d["levels"].items():
                    rows.append((tr, te, lv, m))

        # long-format CSV
        cols = ["train_set", "test_set", "level", "iou_before", "iou_after",
                "delta_iou_pp", "precision_after", "recall_after", "tiles_scored",
                "tiles_excluded_emptied", "boundary_iou_r2_after", "boundary_iou_r3_after"]
        with open(SENS / f"{exp}_results.csv", "w", newline="") as f:
            w = csv.writer(f)
            w.writerow(cols)
            for tr, te, lv, m in rows:
                bt = m.get("boundary_tolerant_iou_after", {})
                w.writerow([tr, te, lv, f"{m['before_iou']:.4f}", f"{m['after_iou']:.4f}",
                            f"{m['delta_iou_pp']:.2f}", f"{m['after_precision']:.4f}",
                            f"{m['after_recall']:.4f}", m["tiles_scored"],
                            m["tiles_excluded_emptied"],
                            f"{bt['2']:.4f}" if "2" in bt else "",
                            f"{bt['3']:.4f}" if "3" in bt else ""])

        # markdown: long table + compact after-IoU matrices per level
        lines = [f"# M5 Phase 2 — {exp} sensitivity (all 9 train-test pairs)", "",
                 "Every score: IoU BEFORE, IoU AFTER, change in percentage points, "
                 "precision and recall AFTER. Threshold 0.5, model frozen, "
                 "one factor at a time.", ""]
        if exp == "resolution":
            lines += ["Effective resolution: WHU/Inria native 0.3 m → 0.6 m (0.5), "
                      "1.2 m (0.25); Mass native 1 m → 2 m (0.5), 4 m (0.25). "
                      "The 0.25 level brings the 0.3 m datasets to approximately "
                      "Massachusetts' native resolution.", ""]
        if exp == "boundary":
            lines += ["Predictions stored once, only reference masks modified. "
                      "Shifts: 2 px = 0.6 m (WHU/Inria) / 2 m (Mass); "
                      "5 px = 1.5 m / 5 m. Boundary-tolerant IoU: dilate both "
                      "prediction and mask by r=2 (primary) / r=3 (robustness), "
                      "3x3 structuring element, then ordinary IoU.", ""]
        header = ["train", "test", "level", "IoU before", "IoU after", "Δ pp",
                  "precision after", "recall after"]
        if exp == "boundary":
            header += ["tol IoU r2 after", "tol IoU r3 after", "tiles scored", "tiles excluded"]
        lines += ["## Per-pair, per-level results", "", "| " + " | ".join(header) + " |",
                  "|" + "|".join(["---"] * len(header)) + "|"]
        for tr, te, lv, m in rows:
            r = [tr, te, lv, f"{m['before_iou']:.4f}", f"{m['after_iou']:.4f}",
                 f"{m['delta_iou_pp']:+.2f}", f"{m['after_precision']:.4f}",
                 f"{m['after_recall']:.4f}"]
            if exp == "boundary":
                bt = m.get("boundary_tolerant_iou_after", {})
                r += [f"{bt['2']:.4f}", f"{bt['3']:.4f}", str(m["tiles_scored"]),
                      str(m["tiles_excluded_emptied"])]
            lines.append("| " + " | ".join(r) + " |")
        lines += ["", "## After-IoU matrices by level (rows = train, columns = test)", ""]
        for lv in levels:
            lines += [f"### {lv}", "", "| train\\test | " + " | ".join(TEST) + " |",
                      "|---|---|---|---|"]
            for tr in TRAIN:
                vals = []
                for te in TEST:
                    m = load(exp, tr, te)["levels"].get(lv)
                    vals.append(f"{m['after_iou']:.4f}" if m else "—")
                lines.append(f"| {tr} | " + " | ".join(vals) + " |")
            lines.append("")
        (SENS / f"{exp}_matrix.md").write_text("\n".join(lines) + "\n")

        # one plot per experiment: IoU vs level, 9 pairs, 3 panels by train model
        fig, axes = plt.subplots(1, 3, figsize=(15 if exp == "boundary" else 13, 4.5), sharey=True)
        styles = ["-", "--", "-.", ":"]
        for ax, tr in zip(axes, TRAIN):
            for k, te in enumerate(TEST):
                d = load(exp, tr, te)
                ys = [d["levels"][lv]["after_iou"] for lv in levels]
                ax.plot(range(len(levels)), ys, marker="o", ms=3,
                        ls=styles[k], label=f"→ {te}")
            ax.set_xticks(range(len(levels)))
            ax.set_xticklabels(levels, rotation=90 if exp != "resolution" else 0, fontsize=7)
            ax.set_xlabel("Level of change")
            ax.set_title(f"trained on {tr}")
            ax.grid(alpha=0.3)
            ax.set_ylim(0, 1)
        axes[0].set_ylabel("Test IoU after change")
        axes[0].legend(fontsize=8)
        fig.suptitle(f"M5: test IoU vs {exp} level (all 9 train-test pairs, frozen models)")
        fig.tight_layout()
        fig.savefig(SENS / f"{exp}_iou_vs_level.png", dpi=150)
        plt.close(fig)
        print(f"wrote {exp}_matrix.md, {exp}_results.csv, {exp}_iou_vs_level.png "
              f"({len(rows)} rows)", flush=True)


if __name__ == "__main__":
    main()
