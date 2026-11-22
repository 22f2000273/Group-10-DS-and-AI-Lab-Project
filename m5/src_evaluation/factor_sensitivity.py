#!/usr/bin/env python3
"""M5 factor-sensitivity experiments — test-time evaluation only.

Reuses src.evaluation.metrics.ConfusionAccumulator for ALL scoring (IoU,
precision, recall, F1 and boundary-tolerant IoU) and src.data.dataset for
loading. No model is retrained; only test images or reference masks change.

Experiments:
  resolution — downsample then upsample test images (bilinear), re-run inference
  boundary   — predictions stored once, reference masks shifted/eroded/dilated,
               re-score only (ordinary + boundary-tolerant IoU at r=2,3)
  appearance — brightness/contrast/saturation on test images, re-run inference

Threshold is fixed at 0.5 everywhere (configs/factor_sensitivity.json).
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import torch
import torch.nn.functional as F

from src.data.dataset import TileDataset, make_loader
from src.evaluation.metrics import ConfusionAccumulator

LEVELS = {
    "resolution": lambda cfg: {l["name"]: l for l in cfg["resolution"]["levels"]},
    "boundary": lambda cfg: _boundary_levels(cfg),
    "appearance": lambda cfg: {l["name"]: l for l in cfg["appearance"]["levels"]},
}


def _boundary_levels(cfg):
    b = cfg["boundary"]
    out = {"unmodified": {"kind": "none"}}
    for n in b["shift_px"]:
        for axis in b["axes"]:
            for sign in (-1, 1):
                out[f"shift_{axis}{sign * n}"] = {"kind": "shift", "axis": axis, "px": sign * n}
    for n in b["morph_iters"]:
        out[f"erode_{n}"] = {"kind": "erode", "iters": n}
        out[f"dilate_{n}"] = {"kind": "dilate", "iters": n}
    return out


def build_model_from_ckpt(ckpt_path):
    from src.models.model import build_model
    cfg = json.loads((Path(ckpt_path).parent / "config.json").read_text())
    model = build_model(cfg.get("arch", "unet"), pretrained=False)
    state = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    model.load_state_dict(state["model"])
    return model


@torch.no_grad()
def collect_predictions(model, loader, device, image_transform=None):
    """Return binary predictions / original masks / tile names (CPU, uint8)."""
    preds, masks, names = [], [], []
    for batch in loader:
        img = batch["image"].to(device)
        if image_transform is not None:
            img = image_transform(img)
        logits = model(img)
        preds.append((torch.sigmoid(logits) > 0.5).to(torch.uint8).cpu())
        masks.append(batch["mask"].to(torch.uint8).cpu())
        names.extend(batch["name"])
    if not preds:
        raise RuntimeError("empty loader")
    return torch.cat(preds), torch.cat(masks), names


def image_transform(experiment, level, cfg):
    if experiment == "resolution":
        s = float(level["scale"])
        size = int(round(cfg["tile_size"] * s))
        if s == 1.0:
            return None
        def tx(img):
            small = F.interpolate(img, size=(size, size), mode="bilinear", align_corners=False)
            return F.interpolate(small, size=(cfg["tile_size"], cfg["tile_size"]),
                                 mode="bilinear", align_corners=False)
        return tx
    if experiment == "appearance":
        kind, f = level["kind"], float(level["factor"])
        if kind == "brightness":
            return lambda img: (img * f).clamp(0, 1)
        if kind == "contrast":
            def tx(img):
                mu = img.mean(dim=(1, 2, 3), keepdim=True)
                return (mu + f * (img - mu)).clamp(0, 1)
            return tx
        if kind == "saturation":
            def tx(img):
                g = img.mean(dim=1, keepdim=True)
                return (g + f * (img - g)).clamp(0, 1)
            return tx
    return None


def dilate(mask, iters):
    out = mask.float()
    for _ in range(int(iters)):
        out = F.max_pool2d(out, kernel_size=3, stride=1, padding=1)
    return out > 0.5


def erode(mask, iters):
    out = 1.0 - mask.float()
    for _ in range(int(iters)):
        out = F.max_pool2d(out, kernel_size=3, stride=1, padding=1)
    return (1.0 - out) > 0.5


def shift(mask, axis, px):
    out = torch.zeros_like(mask)
    n, h, w = mask.shape[0], mask.shape[-2], mask.shape[-1]
    if axis == "x":
        src0, src1 = (0, w - px) if px > 0 else (-px, w)
        dst0, dst1 = (px, w) if px > 0 else (0, w + px)
        out[..., dst0:dst1] = mask[..., src0:src1]
    else:
        src0, src1 = (0, h - px) if px > 0 else (-px, h)
        dst0, dst1 = (px, h) if px > 0 else (0, h + px)
        out[..., src0:src1, :] = mask[..., dst0:dst1, :]
    return out


def modified_masks(masks, level):
    kind = level["kind"]
    if kind == "none":
        return masks.clone()
    if kind == "shift":
        return shift(masks, level["axis"], int(level["px"]))
    if kind == "erode":
        return erode(masks, level["iters"])
    if kind == "dilate":
        return dilate(masks, level["iters"])
    raise ValueError(f"unknown boundary level: {kind}")


def score(preds, masks, cfg, boundary_rs=()):
    """ALL scoring goes through ConfusionAccumulator (no reimplementation)."""
    if preds.numel() == 0:
        return None
    acc = ConfusionAccumulator()
    acc.update(preds.float(), masks.float(), threshold=float(cfg["threshold"]))
    out = acc.compute()
    if boundary_rs:
        out["boundary_tolerant_iou"] = {}
        for r in boundary_rs:
            acc_b = ConfusionAccumulator()
            acc_b.update(dilate(preds, r).float(), dilate(masks, r).float(),
                         threshold=float(cfg["threshold"]))
            out["boundary_tolerant_iou"][str(r)] = acc_b.compute()["iou"]
    return out


def score_boundary_level(preds, orig_masks, level, cfg):
    """Returns before/after scores + exclusion counts for one mask-modification level."""
    mod = modified_masks(orig_masks, level)
    before_active = torch.ones(orig_masks.shape[0], dtype=torch.bool)
    if cfg["boundary"].get("exclude_tiles_emptied_by_erosion", True):
        emptied = (orig_masks.flatten(1).sum(1) > 0) & (mod.flatten(1).sum(1) == 0)
        n_emptied = int(emptied.sum())
        before_active = ~emptied
    else:
        n_emptied = 0
    idx = before_active.nonzero(as_tuple=True)[0]
    rs = cfg["boundary"]["boundary_tolerant_r"]
    before = score(preds[idx], orig_masks[idx], cfg, boundary_rs=rs)
    after = score(preds[idx], mod[idx], cfg, boundary_rs=rs)
    return before, after, n_emptied


def main(argv=None):
    ap = argparse.ArgumentParser(description="M5 factor sensitivity (test-time only)")
    ap.add_argument("--experiment", required=True, choices=list(LEVELS))
    ap.add_argument("--level", required=True, help="level name from config, or 'all'")
    ap.add_argument("--checkpoint", required=True)
    ap.add_argument("--data_root", required=True)
    ap.add_argument("--dataset", required=True, choices=["whu", "inria", "mass"])
    ap.add_argument("--config", default="configs/factor_sensitivity.json")
    ap.add_argument("--pred_cache", default=None, help="boundary: .pt file to store/reuse predictions")
    ap.add_argument("--out", required=True, help="output JSON path")
    ap.add_argument("--batch_size", type=int, default=8)
    args = ap.parse_args(argv)

    cfg = json.loads(Path(args.config).read_text())
    levels = LEVELS[args.experiment](cfg)
    if args.level != "all" and args.level not in levels:
        raise SystemExit(f"unknown level '{args.level}'; available: {sorted(levels)}")

    torch.backends.cudnn.benchmark = False
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = build_model_from_ckpt(args.checkpoint).to(device).eval()
    ld = make_loader(TileDataset(args.data_root, args.dataset, "test"),
                     batch_size=args.batch_size, shuffle=False, num_workers=0, seed=0)

    results = {"experiment": args.experiment, "dataset": args.dataset,
               "checkpoint": str(Path(args.checkpoint).resolve()),
               "threshold": cfg["threshold"], "levels": {}}

    if args.experiment == "boundary":
        cache = Path(args.pred_cache) if args.pred_cache else None
        if cache is not None and cache.exists():
            blob = torch.load(cache, map_location="cpu", weights_only=False)
            preds, masks, names = blob["preds"], blob["masks"], blob["names"]
        else:
            with torch.no_grad():
                preds, masks, names = collect_predictions(model, ld, device)
            if cache is not None:
                cache.parent.mkdir(parents=True, exist_ok=True)
                torch.save({"preds": preds, "masks": masks, "names": names}, cache)
        # baseline (unmodified) ordinary + boundary IoU, with no exclusions
        base = score(preds, masks, cfg, boundary_rs=cfg["boundary"]["boundary_tolerant_r"])
        results["baseline_unmodified"] = base
        chosen = [args.level] if args.level != "all" else [n for n in levels if n != "unmodified"]
        for name in chosen:
            before, after, emptied = score_boundary_level(preds, masks, levels[name], cfg)
            results["levels"][name] = {
                "tiles_total": len(names), "tiles_scored": int(before["n_pixels"] // (512 * 512)),
                "tiles_excluded_emptied": emptied,
                "before_iou": before["iou"], "after_iou": after["iou"],
                "delta_iou_pp": 100 * (after["iou"] - before["iou"]),
                "after_precision": after["precision"], "after_recall": after["recall"],
                "boundary_tolerant_iou_after": after.get("boundary_tolerant_iou", {}),
                "boundary_tolerant_iou_before": before.get("boundary_tolerant_iou", {}),
            }
    else:
        with torch.no_grad():
            base_preds, masks, _ = collect_predictions(model, ld, device)
        base_score = score(base_preds, masks, cfg)
        results["baseline_unmodified"] = base_score
        chosen = [args.level] if args.level != "all" else list(levels)
        for name in chosen:
            tx = image_transform(args.experiment, levels[name], cfg)
            with torch.no_grad():
                preds, _, _ = collect_predictions(model, ld, device, image_transform=tx)
            after = score(preds, masks, cfg)
            results["levels"][name] = {
                "tiles_total": len(base_preds), "tiles_scored": len(base_preds),
                "tiles_excluded_emptied": 0,
                "before_iou": base_score["iou"], "after_iou": after["iou"],
                "delta_iou_pp": 100 * (after["iou"] - base_score["iou"]),
                "after_precision": after["precision"], "after_recall": after["recall"],
            }

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(results, indent=2) + "\n")
    print(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
