#!/usr/bin/env python3
"""M5 Phase 3 — worst-tile FP/FN overlays and per-pair error listings.

Reads the stored binary predictions from Phase 2 (no inference, no retraining).
For each of the 9 train-test pairs: per-tile IoU, worst 10 tiles, FP/FN overlay
PNGs on the original test image, and one 10-tile contact sheet per pair.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import torch
from PIL import Image, ImageDraw

REPO = Path(__file__).resolve().parents[2]
SENS = REPO / "training" / "factor_sensitivity"
RES = SENS / "results"
DATA = Path("/home/bcilab/DSAI/data_view")
FOLDER = {"whu": "WHU", "inria": "Inria", "mass": "Mass"}
TRAIN = ("mass", "whu", "inria")
TEST = ("whu", "inria", "mass")


def overlay(image_path, pred, mask):
    img = np.asarray(Image.open(image_path).convert("RGB"), dtype=np.float32) / 255.0
    p = pred[0].numpy().astype(bool)
    m = mask[0].numpy().astype(bool)
    out = img.copy()
    out[p & m] = 0.35 * out[p & m] + 0.65 * np.array([0.0, 1.0, 0.0])  # TP green
    out[p & ~m] = 0.30 * out[p & ~m] + 0.70 * np.array([1.0, 0.0, 0.0])  # FP red
    out[~p & m] = 0.30 * out[~p & m] + 0.70 * np.array([0.0, 0.4, 1.0])  # FN blue
    return Image.fromarray((out * 255).astype(np.uint8))


def main():
    summary = {}
    for tr in TRAIN:
        for te in TEST:
            blob = torch.load(RES / f"preds_{tr}_{te}.pt", map_location="cpu", weights_only=False)
            preds, masks, names = blob["preds"], blob["masks"], blob["names"]
            inter = (preds & masks).flatten(1).sum(1).float()
            union = ((preds | masks).flatten(1).sum(1)).float()
            iou = torch.where(union > 0, inter / union, torch.ones_like(inter))
            order = torch.argsort(iou)[:10]
            out_dir = SENS / "errors" / f"{tr}_{te}"
            out_dir.mkdir(parents=True, exist_ok=True)
            tiles = []
            for rank, idx in enumerate(order):
                i = int(idx)
                name = names[i]
                img_path = DATA / FOLDER[te] / "test" / "images" / f"{name}.png"
                im = overlay(img_path, preds[i], masks[i])
                out_path = out_dir / f"{rank + 1:02d}_{name}_overlay.png"
                im.save(out_path)
                tiles.append((rank + 1, name, float(iou[i]), str(out_path)))
            # contact sheet (2 columns x 5 rows) for visual pattern inspection
            thumbs = []
            for _, name, score, p in tiles:
                t = Image.open(p).resize((256, 256))
                d = ImageDraw.Draw(t)
                d.rectangle([0, 0, 255, 18], fill="black")
                d.text((3, 3), f"{name[-14:]}  IoU {score:.3f}", fill="white")
                thumbs.append(t)
            sheet = Image.new("RGB", (512, 5 * 256), "white")
            for k, t in enumerate(thumbs):
                sheet.paste(t, ((k % 2) * 256, (k // 2) * 256))
            sheet.save(out_dir / "worst10_contact_sheet.png")
            summary[f"{tr}_to_{te}"] = tiles
            print(f"[ERRORS] {tr}->{te}: worst IoU {tiles[0][2]:.4f} "
                  f"({tiles[0][1]}), 10 overlays + contact sheet", flush=True)

        lines = ["# M5 Phase 3 — error examination (baseline models, frozen, test split)", "",
                 "Per-tile IoU = intersection/union of thresholded prediction (0.5) and reference "
                 "mask. FP = red, FN = blue, TP = green in overlays. Only patterns visible in "
                 "the contact sheets are described below.", ""]
        for key, tiles in summary.items():
            lines += [f"## {key}", "", "| rank | tile | per-tile IoU | overlay |",
                      "|---|---|---|---|"]
            for rank, name, s, p in tiles:
                lines.append(f"| {rank} | {name} | {s:.4f} | {p} |")
            lines += ["", "Dominant pattern: (to be filled after visual inspection of the "
                      "contact sheet — see error_patterns.txt).", ""]
        (SENS / "error_examination.txt").write_text("\n".join(lines) + "\n")
    print("PHASE_3_OVERLAYS_COMPLETE", flush=True)


if __name__ == "__main__":
    main()
