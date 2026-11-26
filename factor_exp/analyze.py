#!/usr/bin/env python3
"""PHASE 5 — bootstrap statistics, isolation tables and figures.

Reads the long-form condition CSVs and per-tile npz caches produced by phases
0-4. Every table/figure caption states: sensitivity to an intervention, not
proof of cause.
"""
from __future__ import annotations

import csv
import json
import os
import sys
from collections import defaultdict
from pathlib import Path
import re

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT.parent), str(ROOT)]
from factor_exp import metrics_ext as mx  # noqa: E402
from factor_exp.config import OUT, load_config  # noqa: E402

CFG = load_config()
SMOKE = os.environ.get("M5_SMOKE") == "1"
TABLES = ROOT / "smoke" / "results" if SMOKE else OUT / "tables"
FIG = ROOT / "smoke" / "figures" if SMOKE else OUT / "figures"
FIND = ROOT / "smoke" / "smoke_analysis.txt" if SMOKE else OUT / "phase5_analysis.txt"
B = int(os.environ.get("M5_BOOTSTRAP_B", CFG["bootstrap"]["B"]))
CAPTION = "Sensitivity to an intervention, not proof of cause."


def read_csv(name):
    p = TABLES / name
    if not p.exists():
        return []
    with open(p) as f:
        return list(csv.DictReader(f))


def load_counts(row):
    npz = row.get("npz", "")
    if not npz or not Path(npz).exists():
        return None
    z = np.load(npz, allow_pickle=False)
    return (z["tp"], z["fp"], z["fn"], z["clusters"])


HEADLINE = {"identity", "matched_gsd", "equal_GSD_control", "matched_mean_std",
            "matched_hist", "self_match_mean_std", "self_match_hist", "both",
            "unmodified", "boundary_r2", "boundary_r3"}


def is_headline(row):
    return row.get("subset") == "0" and row.get("variant") in HEADLINE


def ci_for(row):
    d = load_counts(row)
    if d is None:
        return "n/a"
    tp, fp, fn, cl = d
    lo, hi = mx.cluster_bootstrap({"a": (tp, fp, fn)}, cl, B=B, seed=CFG["bootstrap"]["seed"])["a"]
    return f"[{lo:.4f}, {hi:.4f}]"


def delta_ci(a, b):
    da, db = load_counts(a), load_counts(b)
    if da is None or db is None:
        return "n/a"
    lo, hi = mx.paired_delta_ci(da[:3], db[:3], da[3], B=B, seed=CFG["bootstrap"]["seed"])
    return f"[{100 * lo:+.2f}, {100 * hi:+.2f}] pp"


def wide(rows, key):
    """dict (train,seed,test) -> variant -> row."""
    out = defaultdict(dict)
    for r in rows:
        k = (r["train_set"], int(r["seed"]), r["test_set"])
        v = r["variant"]
        old = out[k].get(v)
        if old is not None and old.get("npz") and not r.get("npz"):
            continue
        out[k][v] = r
    return out


def md_table(path, header, rows):
    lines = ["| " + " | ".join(header) + " |", "|" + "|".join(["---"] * len(header)) + "|"]
    lines += ["| " + " | ".join(str(x) for x in r) + " |" for r in rows]
    Path(path).write_text("\n".join(lines) + "\n")


def main():
    TABLES.mkdir(parents=True, exist_ok=True)
    FIG.mkdir(parents=True, exist_ok=True)
    ident = read_csv("identity_rows.csv")
    seed_std = {}
    for tr in ("whu", "inria", "mass"):
        vals = [float(r["iou"]) for r in ident if r["train_set"] == tr
                and r["test_set"] == tr and r["subset"] == "0"]
        seed_std[tr] = float(np.std(vals)) if len(vals) > 1 else 0.0
    res = read_csv("resolution_rows.csv")
    ann = read_csv("annotation_rows.csv")
    app = read_csv("appearance_rows.csv")
    comb = read_csv("combined_rows.csv")
    allrows = ident + res + ann + app + comb
    lines = [f"PHASE 5 — statistics (bootstrap B={B}, paired cluster resampling)", "", CAPTION, ""]

    # identity matrix + RTD (seed 42, full test sets)
    ids = {(r["train_set"], r["test_set"]): float(r["iou"]) for r in ident if int(r["seed"]) == 42}
    if ids:
        order = ["whu", "inria", "mass"]
        mat = [[ids.get((t, s), float("nan")) for s in order] for t in order]
        md_table(TABLES / "identity_matrix.md", ["train\\test"] + order,
                 [[t] + [f"{v:.4f}" for v in row] for t, row in zip(order, mat)])
        rtd = [[0.0 if i == j else (mat[i][i] - mat[i][j]) / mat[i][i] * 100
                for j in range(3)] for i in range(3)]
        md_table(TABLES / "rtd_matrix.md", ["train\\test"] + order,
                 [[t] + [f"{v:.2f}" for v in row] for t, row in zip(order, rtd)])

    # sweep tables (all rows, with subset flag + CIs where available)
    for name, rows in (("resolution_sweep", res), ("annotation_sensitivity", ann),
                       ("appearance_sensitivity", app), ("combined_2x2", comb)):
        if rows:
            md_table(TABLES / f"{name}.md",
                     ["train", "seed", "test", "variant", "param", "value", "subset",
                      "n_tiles", "iou", "iou_95ci", "precision", "recall"],
                     [[r["train_set"], r["seed"], r["test_set"], r["variant"], r["param"],
                       r["value"], r["subset"], r["n_tiles"], f"{float(r['iou']):.4f}",
                       ci_for(r) if is_headline(r) else "n/a (sweep)",
                       f"{float(r['precision']):.4f}", f"{float(r['recall']):.4f}"]
                      for r in rows])

    # conclusion table: one row per cross pair (seed-averaged when >1 seed)
    wid = wide(allrows, "variant")
    conclusion = []
    for (tr, seed, te), rowmap in sorted(wid.items()):
        if tr == te or "identity" not in rowmap:
            continue
        base = rowmap["identity"]
        inrow = wid.get((tr, seed, tr), {}).get("identity")
        if inrow is None:
            continue
        total_drop = float(inrow["iou"]) - float(base["iou"])
        recs = {}
        for fac, key in (("matched_gsd", "matched_gsd"), ("matched_mean_std", "matched_mean_std"),
                         ("both", "both")):
            r = rowmap.get(key)
            if r is None:
                recs[fac] = ("n/a", "n/a", "n/a", "n/a", "no")
                continue
            frac, delta = mx.fraction_recovered(float(r["iou"]), float(base["iou"]),
                                                float(inrow["iou"]), CFG["fraction_drop_guard"])
            ci = delta_ci(r, base)
            mm = re.search(r"\[([+-]?\d+\.\d+), ([+-]?\d+\.\d+)\]", ci) if ci != "n/a" else None
            excl = bool(mm) and (float(mm.group(1)) > 0 or float(mm.group(2)) < 0)
            clear = excl and isinstance(delta, float) and abs(delta) > 2 * seed_std.get(tr, 0.0)
            recs[fac] = (f"{100 * delta:+.2f}" if isinstance(delta, float) else delta,
                         f"{100 * frac:.1f}%" if isinstance(frac, float) else frac,
                         ci, "yes" if clear else "no", f"{float(r['iou']):.4f}")
        res_iou = float(rowmap.get("matched_gsd", base)["iou"])
        app_iou = float(rowmap.get("matched_mean_std", base)["iou"])
        both_iou = float(rowmap.get("both", base)["iou"])
        inter = (both_iou - float(base["iou"])) - (res_iou - float(base["iou"])) - \
                (app_iou - float(base["iou"]))
        resid = float(inrow["iou"]) - both_iou
        conclusion.append([tr, seed, te, f"{total_drop * 100:+.2f}",
                           *recs["matched_gsd"][:4], *recs["matched_mean_std"][:4],
                           *recs["both"][:4], f"{inter * 100:+.2f}",
                           f"{resid * 100:+.2f}", f"{100 * resid / total_drop:.1f}%" if abs(total_drop) > 1e-9 else "n/a"])
    header = ["train", "seed", "test", "total_drop_pp", "gsd_dpp", "gsd_pct", "gsd_ci", "gsd_clear",
              "app_dpp", "app_pct", "app_ci", "app_clear", "both_dpp", "both_pct", "both_ci",
              "both_clear", "interaction_pp", "unexplained_pp", "unexplained_pct"]
    if conclusion:
        md_table(TABLES / "conclusion_table.md", header, conclusion)
        with open(TABLES / "conclusion_table.csv", "w", newline="") as f:
            w = csv.writer(f); w.writerow(header); w.writerows(conclusion)

    # seed mean ± std per train_set for headline conditions
    for tr in ("whu", "inria", "mass"):
        vals = [float(r["iou"]) for r in ident if r["train_set"] == tr and r["test_set"] == tr and r["subset"] == "0"]
        if len(vals) > 1:
            lines.append(f"Seed spread {tr} in-domain IoU: mean {np.mean(vals):.4f} ± {np.std(vals):.4f} (n={len(vals)})")
        elif vals:
            lines.append(f"Only one seed for {tr} in-domain IoU ({vals[0]:.4f}) — bootstrap rule only")
    lines += ["", "'clear' = bootstrap CI of delta excludes 0 AND |delta| > 2x seed std "
              "(seed std from in-domain IoU across seeds; one seed per condition row => "
              "bootstrap rule dominates).", "", "Mass-test warning: 40 tiles / 10 source images → all Mass-test CIs are wide.", "",
              f"Conclusion rows: {len(conclusion)}", CAPTION]
    FIND.parent.mkdir(parents=True, exist_ok=True)
    FIND.write_text("\n".join(lines) + "\n")

    # figures with captions
    def savefig(name, title, xlabel, series, xvals=None):
        fig, ax = plt.subplots(figsize=(7, 4))
        for label, ys in series.items():
            xs = xvals if xvals is not None else range(len(ys))
            ax.plot(xs, ys, marker="o", ms=3, label=label)
        ax.set_xlabel(xlabel); ax.set_ylabel("Test IoU")
        ax.set_title(title + "\n" + CAPTION, fontsize=9)
        ax.set_ylim(0, 1); ax.grid(alpha=0.3)
        if len(series) <= 12:
            ax.legend(fontsize=6)
        fig.tight_layout(); fig.savefig(FIG / name, dpi=130); plt.close(fig)

    if res:
        gs = sorted({r["value"] for r in res if r["variant"] == "rescale"})
        for te in ("whu", "inria", "mass"):
            s = {}
            for tr in ("whu", "inria", "mass"):
                pts = [next((float(r["iou"]) for r in res if r["train_set"] == tr and
                             r["test_set"] == te and r["variant"] == "rescale" and r["value"] == g), None)
                       for g in gs]
                if all(p is not None for p in pts):
                    s[f"{tr}->{te}"] = pts
            if s:
                savefig(f"gsd_curves_{te}.png", f"IoU vs target GSD (test={te})", "target GSD (m)", s, gs)
    if app:
        s = defaultdict(list)
        for r in app:
            if r["variant"] == "brightness":
                s[f"{r['train_set']}->{r['test_set']}"].append(float(r["iou"]))
        if s:
            savefig("appearance_curves.png", "IoU vs appearance strength", "brightness factor", s)
    if conclusion:
        pairs = [f"{r[0]}->{r[2]}" for r in conclusion]
        got = [r[5] for r in conclusion if isinstance(r[5], str) and r[5].endswith("%")]
        if got:
            fig, ax = plt.subplots(figsize=(8, 4))
            ax.bar(pairs[:len(got)], [float(x.rstrip('%')) for x in got])
            ax.set_ylabel("% of cross-dataset drop recovered by matched GSD")
            ax.set_title("Recovery by matching GSD\n" + CAPTION, fontsize=9)
            ax.tick_params(axis="x", rotation=60, labelsize=7)
            fig.tight_layout(); fig.savefig(FIG / "recovery_bar.png", dpi=130); plt.close(fig)

    # GSD curves for each test set: rescale + roundtrip per train set
    if res:
        gs_sorted = sorted({float(r["value"]) for r in res if r["variant"] in ("rescale", "roundtrip")})
        for te in ("whu", "inria", "mass"):
            fig, ax = plt.subplots(figsize=(7, 4))
            for tr in ("whu", "inria", "mass"):
                for variant, style in (("rescale", "-"), ("roundtrip", "--")):
                    xs, ys = [], []
                    for g in gs_sorted:
                        rr = next((r for r in res if r["train_set"] == tr and r["test_set"] == te
                                   and r["variant"] == variant and abs(float(r["value"]) - g) < 1e-9), None)
                        if rr:
                            xs.append(g); ys.append(float(rr["iou"]))
                    if ys:
                        ax.plot(xs, ys, marker="o", ms=3, ls=style, label=f"{tr} {variant}")
            ax.set_xlabel("target GSD (m)"); ax.set_ylabel("Test IoU")
            ax.set_title(f"IoU vs GSD (test={te})\n" + CAPTION, fontsize=9)
            ax.grid(alpha=0.3); ax.legend(fontsize=6, ncol=2)
            fig.tight_layout(); fig.savefig(FIG / f"gsd_curves_{te}.png", dpi=130); plt.close(fig)
    if ann:
        fig, ax = plt.subplots(figsize=(8, 4))
        for tr in ("whu", "inria", "mass"):
            for variant in ("shift", "erode", "dilate", "boundary_r2", "band_tolerant"):
                pts = [float(r["iou"]) for r in ann if r["train_set"] == tr and r["test_set"] == tr
                       and r["variant"] == variant and r["seed"] == "42"]
                if pts:
                    ax.plot(range(len(pts)), pts, marker="o", ms=3, label=f"{tr} {variant}")
        ax.set_xlabel("level index"); ax.set_ylabel("Test IoU")
        ax.set_title("Annotation sensitivity (diagonal pairs)\n" + CAPTION, fontsize=9)
        ax.grid(alpha=0.3); ax.legend(fontsize=6, ncol=3)
        fig.tight_layout(); fig.savefig(FIG / "annotation_curves.png", dpi=130); plt.close(fig)
    if conclusion:
        fig, ax = plt.subplots(figsize=(8, 4))
        i = [f"{r[0]}->{r[2]}" for r in conclusion]
        dr = [float(r[16]) for r in conclusion]
        ax.bar(i, dr); ax.axhline(0, color="k", lw=0.8)
        ax.set_ylabel("interaction (pp)"); ax.tick_params(axis="x", rotation=60, labelsize=7)
        ax.set_title("2x2 interaction\n" + CAPTION, fontsize=9)
        fig.tight_layout(); fig.savefig(FIG / "interaction_chart.png", dpi=130); plt.close(fig)

    print(f"analyze: {len(allrows)} rows, {len(conclusion)} conclusion rows, findings {FIND}")


if __name__ == "__main__":
    main()
