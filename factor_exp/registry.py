#!/usr/bin/env python3
"""STEP 0 — discover FINAL baseline runs and test-source clusters. New files only."""
from __future__ import annotations

import csv
import json
import sys
from collections import defaultdict
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))

META = Path("/home/bcilab/DSAI/prepared_dataset/metadata.csv")
OUT = REPO / "training" / "factor_isolation"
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
    """Selected M4-HPO models (one per dataset x seed 42/43/44)."""
    wanted = {
        ("whu", 42): "hpo/phase1_whu_lr3e4",
        ("whu", 43): "hpo/phase3_whu_seed43",
        ("whu", 44): "hpo/phase3_whu_seed44",
        ("inria", 42): "hpo/phase2_inria_sgd",
        ("inria", 43): "hpo/phase3_inria_seed43",
        ("inria", 44): "hpo/phase3_inria_seed44",
        ("mass", 42): "hpo/phase1_mass_lr3e4",
        ("mass", 43): "hpo/phase3_mass_seed43",
        ("mass", 44): "hpo/phase3_mass_seed44",
    }
    models = []
    for (ds, seed), rel in sorted(wanted.items()):
        run = REPO / "runs" / rel
        for f in ("results.json", "config.json", "best.pt"):
            if not (run / f).exists():
                raise SystemExit(f"selected model missing {f}: {run}")
        models.append({"train_set": ds, "seed": seed, "checkpoint": str(run / "best.pt"),
                       "config": str(run / "config.json"), "results": str(run / "results.json")})
    return models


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

    lines = ["STEP 0 — registry and cluster counts", "", "Selected M4-HPO reference models:"]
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
    lines.append("Registry written to training/factor_isolation/models.json")
    (OUT / "step0_registry.txt").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))
    if any(clusters[ds] != EXPECTED_CLUSTERS[ds] or tiles[ds] != EXPECTED_TILES[ds] for ds in DATASETS):
        raise SystemExit(2)


if __name__ == "__main__":
    main()
