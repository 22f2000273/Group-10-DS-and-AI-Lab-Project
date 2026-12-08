#!/usr/bin/env python3
"""SANITY GATE: plain IoU at threshold 0.5 vs the M5 identity matrix."""
from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT.parent), str(ROOT)]

from factor_exp.common import load_model, load_models  # noqa: E402
from factor_exp.runner import evaluate_condition  # noqa: E402

EXPECTED = {
    ("whu", "whu"): 0.8783, ("whu", "inria"): 0.4022, ("whu", "mass"): 0.3698,
    ("inria", "whu"): 0.7313, ("inria", "inria"): 0.7394, ("inria", "mass"): 0.3083,
    ("mass", "whu"): 0.5670, ("mass", "inria"): 0.1952, ("mass", "mass"): 0.6866,
}
OUT = ROOT / "training" / "extra_tests"
OUT.mkdir(parents=True, exist_ok=True)


def main():
    lines = ["SANITY GATE — plain IoU at threshold 0.5 vs identity matrix", ""]
    bad = []
    matrix = {}
    for rec in load_models():
        model = load_model(rec)
        tr = rec["train_set"]
        for te in ("whu", "inria", "mass"):
            m, _ = evaluate_condition(model, te)
            got = m["iou"]; exp = EXPECTED[(tr, te)]
            matrix[(tr, te)] = got
            ok = round(got, 4) == exp
            lines.append(f"{tr:5s}->{te:5s}: got {got:.10f} | expected {exp:.4f} | {'OK' if ok else 'FAIL'}")
            if not ok:
                bad.append((tr, te, got, exp))
        del model
    lines += ["", f"Mismatches: {len(bad)}"]
    lines += [f"  {b}" for b in bad]
    lines += ["", "Identity matrix (new numbers):"]
    for tr in ("whu", "inria", "mass"):
        lines.append(f"  {tr}: " + ", ".join(f"{matrix[(tr, te)]:.6f}" for te in ("whu", "inria", "mass")))
    (OUT / "sanity_gate.txt").write_text("\n".join(lines) + "\n")
    print("\n".join(lines), flush=True)
    if bad:
        raise SystemExit("SANITY GATE FAILED — stop")


if __name__ == "__main__":
    main()
