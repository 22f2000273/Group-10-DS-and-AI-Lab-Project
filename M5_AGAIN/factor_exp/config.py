#!/usr/bin/env python3
"""Shared config/path helper for M5_AGAIN (never modifies existing files)."""
from __future__ import annotations

import os
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]
REPO = ROOT.parent
OUT = ROOT / "training" / "factor_isolation"
DATA = Path(os.environ.get("M5_DATA_ROOT", "/home/bcilab/DSAI/data_view"))
META = Path("/home/bcilab/DSAI/prepared_dataset/metadata.csv")
FOLDER = {"whu": "WHU", "inria": "Inria", "mass": "Mass"}


def load_config():
    return yaml.safe_load((Path(__file__).parent / "configs" / "factors.yaml").read_text())


CFG = load_config()
