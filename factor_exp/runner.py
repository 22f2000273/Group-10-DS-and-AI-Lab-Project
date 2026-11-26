#!/usr/bin/env python3
"""Core evaluation runner. All scoring through ConfusionAccumulator (band exception in metrics_ext)."""
from __future__ import annotations

import csv
import sys
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import Subset

from factor_exp.config import DATA, FOLDER, META, OUT, REPO
from factor_exp.metrics_ext import (band_mask, counts_from_binary, dilate,
                                    iou_from_counts)

sys.path.insert(0, str(REPO))
from src.data.dataset import TileDataset, make_loader  # noqa: E402
from src.evaluation.metrics import ConfusionAccumulator  # noqa: E402

FIELDS = ["train_set", "seed", "test_set", "factor", "variant", "param", "value",
          "n_tiles", "subset", "iou", "f1", "precision", "recall", "tp", "fp", "fn"]

_CLUSTMAP = None


def cluster_map():
    global _CLUSTMAP
    if _CLUSTMAP is None:
        import csv as _csv
        _CLUSTMAP = {}
        with open(META) as f:
            for r in _csv.DictReader(f):
                if r["split"] == "test":
                    _CLUSTMAP[Path(r["image"]).stem] = str(r["source_id"])
    return _CLUSTMAP


def test_names(test_set):
    d = DATA / FOLDER[test_set] / "test" / "images"
    return sorted(p.stem for p in d.glob("*.png"))


def make_subset(test_set, size=None, seed=0):
    names = test_names(test_set)
    if size is None or size >= len(names):
        return None
    idx = np.random.default_rng(seed).choice(len(names), size=int(size), replace=False)
    return sorted(int(i) for i in idx)


def _binary_from_logits(logits, image_transform=None):
    if image_transform is not None and hasattr(image_transform, "postprocess"):
        logits = image_transform.postprocess(logits)
    return torch.sigmoid(logits.float()) > 0.5


def _consume(pred, msk, bnames, bcids, acc, sinks, mask_transform, metric_mode, band_k, boundary_r):
    tp_l, fp_l, fn_l, n_l, names, cids = sinks
    for i in range(pred.shape[0]):
        p, g = pred[i:i + 1], msk[i:i + 1]
        if mask_transform is not None:
            g = mask_transform(g)
        if metric_mode == "ordinary":
            acc.update(p.float(), g.float(), threshold=0.5)
            tp, fp, fn = counts_from_binary(p[0], g[0])
            n = int(p.numel())
        elif metric_mode == "boundary":
            pp, gg = dilate(p[0], boundary_r, "3x3"), dilate(g[0], boundary_r, "3x3")
            acc.update(pp.float()[None], gg.float()[None], threshold=0.5)
            tp, fp, fn = counts_from_binary(pp, gg)
            n = int(pp.numel())
        elif metric_mode == "band":
            keep = ~band_mask(g[0], band_k)
            pp, gg = p[0][0][keep], g[0][0][keep]
            tp, fp, fn = counts_from_binary(pp, gg)
            if pp.numel():
                acc.update(pp.float()[None, None], gg.float()[None, None], threshold=0.5)
            n = int(keep.sum())
        else:
            raise ValueError(metric_mode)
        tp_l.append(tp); fp_l.append(fp); fn_l.append(fn); n_l.append(n)
        names.append(bnames[i]); cids.append(bcids[i])


def evaluate_condition(model, test_set, image_transform=None, mask_transform=None,
                       subset=None, per_tile=True, metric_mode="ordinary",
                       band_k=0, boundary_r=2, cache_npz=None, pred_cache=None,
                       batch_size=None):
    """Returns aggregate metrics dict + per-tile rows. Model is frozen."""
    # M4 results.json was produced with benchmark=True (train.py:208); use the
    # same setting so the identity control matches at 1e-6 (documented deviation
    # from the prompt's "benchmark OFF" line).
    torch.backends.cudnn.benchmark = True
    was_training = model.training
    model.eval()
    acc = ConfusionAccumulator()
    sinks = ([], [], [], [], [], [])
    saved_preds, saved_masks, saved_names = [], [], []

    if pred_cache is not None and Path(pred_cache).exists():
        blob = torch.load(pred_cache, map_location="cpu", weights_only=False)
        preds_all, masks_all, names_all = blob["preds"], blob["masks"], blob["names"]
        cmap = cluster_map()
        ids_all = [cmap.get(n, n) for n in names_all]
        for i in range(0, len(names_all), 8):
            _consume(preds_all[i:i + 8], masks_all[i:i + 8], names_all[i:i + 8],
                     ids_all[i:i + 8], acc, sinks, mask_transform, metric_mode, band_k, boundary_r)
    else:
        ds = TileDataset(DATA, test_set, "test")
        if subset is not None:
            ds = Subset(ds, subset)
        batch = batch_size or (1 if (image_transform is not None and getattr(image_transform, "needs_batch1", False)) else 8)
        ld = make_loader(ds, batch_size=batch, shuffle=False, num_workers=0, seed=0)
        cmap = cluster_map()
        with torch.no_grad():
            for batchdata in ld:
                img = batchdata["image"].to(next(model.parameters()).device)
                msk = batchdata["mask"]
                if image_transform is not None:
                    img = image_transform(img)
                logits = model(img)
                pred = _binary_from_logits(logits, image_transform)
                if pred_cache is not None:
                    saved_preds.append(pred.cpu()); saved_masks.append(msk.cpu())
                    saved_names.extend(batchdata["name"])
                ids = [cmap.get(n, n) for n in batchdata["name"]]
                _consume(pred.cpu(), msk.cpu(), batchdata["name"], ids, acc, sinks,
                         mask_transform, metric_mode, band_k, boundary_r)
        if pred_cache is not None:
            Path(pred_cache).parent.mkdir(parents=True, exist_ok=True)
            torch.save({"preds": torch.cat(saved_preds), "masks": torch.cat(saved_masks),
                        "names": saved_names}, pred_cache)
    if was_training:
        model.train()

    metrics = acc.compute()
    metrics["iou"] = iou_from_counts(metrics["tp"], metrics["fp"], metrics["fn"])
    tp_l, fp_l, fn_l, n_l, names, cids = sinks
    rows = [{"tile": n, "source_id": c, "tp": tp, "fp": fp, "fn": fn, "n_pixels": npx}
            for n, c, tp, fp, fn, npx in zip(names, cids, tp_l, fp_l, fn_l, n_l)]
    if cache_npz is not None:
        cache_npz = Path(cache_npz)
        cache_npz.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(cache_npz, tp=np.array(tp_l), fp=np.array(fp_l),
                            fn=np.array(fn_l), n_pixels=np.array(n_l),
                            names=np.array(names), clusters=np.array(cids))
    metrics["n_tiles"] = len(rows)
    return metrics, rows


def write_row(path, train_set, seed, test_set, factor, variant, param, value,
              metrics, subset_used, npz_path=""):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    new = not path.exists()
    cols = FIELDS + ["npz"]
    with open(path, "a", newline="") as f:
        w = csv.DictWriter(f, cols)
        if new:
            w.writeheader()
        row = dict(train_set=train_set, seed=seed, test_set=test_set, factor=factor,
                   variant=variant, param=param, value=value, n_tiles=metrics["n_tiles"],
                   subset=int(bool(subset_used)), iou=f"{metrics['iou']:.10f}",
                   f1=f"{metrics['f1']:.10f}", precision=f"{metrics['precision']:.10f}",
                   recall=f"{metrics['recall']:.10f}", tp=metrics["tp"], fp=metrics["fp"],
                   fn=metrics["fn"])
        row["npz"] = npz_path
        w.writerow(row)
