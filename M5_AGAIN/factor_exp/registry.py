#!/usr/bin/env python3
"""STEP 0 — discover FINAL baseline runs and test-source clusters. New files only."""
from __future__ import annotations

import csv
import json
import sys
from collections import defaultdict
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))

META = Path("/home/bcilab/DSAI/prepared_dataset/metadata.csv")
OUT = REPO / "M5_AGAIN" / "training" / "factor_isolation"
DATASETS = ("whu", "inria", "mass")
EXPECTED_CLUSTERS = {"whu": 2416, "inria": 25, "mass": 10}
EXPECTED_TILES = {"whu": 2416, "inria": 2025, "mass": 40}


def cluster_map():
    """tile stem -> (source_id, dataset); WHU = one cluster per tile."""
    out = {}
    with open(META) as f:
        for r in csv.DictReader(f):
            if r["split"] != "test":
                continue
            stem = Path(r["image"]).stem
            out[stem] = (r["source_id"], r["dataset"])
    return out


def discover():
    models = []
    for d in sorted((REPO / "runs").glob("*")):
        if not d.is_dir() or d.name.startswith(("optional", "subset", "equal_budget")):
            continue
        for run in sorted(d.glob("*")):
            if not run.is_dir() or not (run / "results.json").exists() \
               or not (run / "config.json").exists() or not (run / "best.pt").exists():
                continue
            cfg = json.loads((run / "config.json").read_text())
            if cfg.get("arch") != "unet" or cfg.get("pretrained") or cfg.get("dry_run") \
               or cfg.get("subset_size") or cfg.get("max_steps") or cfg.get("loss", "bce_dice") != "bce_dice":
                continue
            if cfg.get("crop") is not None or cfg.get("subset_seed") is not None:
                continue
            name = run.name
            if not (name.startswith("unet_") and "_seed" in name):
                continue
            train_set = cfg.get("train_set") or name.split("_")[1]
            if train_set not in DATASETS:
                continue
            models.append({"train_set": train_set, "seed": int(cfg.get("seed", 42)),
                           "checkpoint": str(run / "best.pt"), "config": str(run / "config.json"),
                           "results": str(run / "results.json")})
    by_pair = defaultdict(list)
    for m in models:
        by_pair[(m["train_set"], m["seed"])].append(m)
    return [v[0] for _, v in sorted(by_pair.items())]


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    models = discover()
    stems = cluster_map()
    clusters = {}
    tiles = {}
    for ds in DATASETS:
        img_dir = Path("/home/bcilab/DSAI/data_view") / {"whu": "WHU", "inria": "Inria", "mass": "Mass"}[ds] / "test" / "images"
        names = sorted(p.stem for p in img_dir.glob("*.png"))
        tiles[ds] = len(names)
        if ds == "whu":
            clusters[ds] = len(names)
        else:
            ids = {stems[n][0] for n in names if n in stems}
            clusters[ds] = len(ids)
    (OUT / "models.json").write_text(json.dumps(models, indent=2) + "\n")

    lines = ["STEP 0 — registry and cluster counts", "", "Discovered final baseline models:"]
    for m in models:
        lines.append(f"  {m['train_set']} seed {m['seed']}: {m['checkpoint']}")
    lines += ["", "Cluster counts (test):"]
    for ds in DATASETS:
        ok = clusters[ds] == EXPECTED_CLUSTERS[ds] and tiles[ds] == EXPECTED_TILES[ds]
        lines.append(f"  {ds}: tiles={tiles[ds]} (expected {EXPECTED_TILES[ds]}), "
                     f"clusters={clusters[ds]} (expected {EXPECTED_CLUSTERS[ds]}) -> {'OK' if ok else 'MISMATCH'}")
    lines.append("")
    for ds in DATASETS:
        if clusters[ds] != EXPECTED_CLUSTERS[ds] or tiles[ds] != EXPECTED_TILES[ds]:
            lines.append(f"STOP: cluster/tile count mismatch for {ds}")
    lines.append("Registry written to M5_AGAIN/training/factor_isolation/models.json")
    (OUT / "step0_registry.txt").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))
    if any(clusters[ds] != EXPECTED_CLUSTERS[ds] or tiles[ds] != EXPECTED_TILES[ds] for ds in DATASETS):
        raise SystemExit(2)


if __name__ == "__main__":
    main()
