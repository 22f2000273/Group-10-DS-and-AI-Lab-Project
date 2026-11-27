#!/usr/bin/env python3
"""Shared model/reference/findings helpers for the factor_exp phase scripts."""
from __future__ import annotations

import json
import sys
from pathlib import Path

from factor_exp.config import OUT, REPO

sys.path.insert(0, str(REPO))


def load_models():
    return json.loads((OUT / "models.json").read_text())


def load_model(rec):
    import torch
    from src.models.model import build_model
    cfg = json.loads(Path(rec["config"]).read_text())
    model = build_model(cfg.get("arch", "unet"), pretrained=False)
    state = torch.load(rec["checkpoint"], map_location="cpu", weights_only=False)
    model.load_state_dict(state["model"])
    return model.cuda() if torch.cuda.is_available() else model


def reference_iou(rec, test_set):
    return json.loads(Path(rec["results"]).read_text())["test"][test_set]["iou"]


def write_findings(name, lines):
    p = OUT / name
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text("\n".join(str(x) for x in lines) + "\n")
    print(f"findings: {p}")
