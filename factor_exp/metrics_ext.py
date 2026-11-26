#!/usr/bin/env python3
"""Extended metric helpers — band tolerance, bootstrap CIs, recovery fraction.

Ordinary IoU/P/R/F1 always comes from src.evaluation.metrics.ConfusionAccumulator.
The only exception is band-tolerant counting, which accumulates TP/FP/FN itself
with band pixels excluded, using the same definitions.
"""
from __future__ import annotations

import numpy as np
import torch
from scipy import ndimage as ndi


def disk(radius: int) -> np.ndarray:
    rr = max(0, int(radius))
    y, x = np.ogrid[-rr:rr + 1, -rr:rr + 1]
    return (x * x + y * y <= rr * rr).astype(np.uint8)


def dilate(mask: torch.Tensor, r: int, element: str = "3x3") -> torch.Tensor:
    """3x3 r iterations (boundary definition) or disk r (band definition)."""
    arr = np.asarray(mask.detach().cpu()).astype(bool).squeeze()
    if arr.ndim != 2:
        raise ValueError(f"dilate expects a 2-D mask, got {arr.shape}")
    if element == "3x3":
        out = ndi.binary_dilation(arr, structure=np.ones((3, 3), bool), iterations=int(r))
    else:
        out = ndi.binary_dilation(arr, structure=disk(r))
    return torch.from_numpy(out)


def erode(mask: torch.Tensor, r: int) -> torch.Tensor:
    arr = np.asarray(mask.detach().cpu()).astype(bool).squeeze()
    if arr.ndim != 2:
        raise ValueError(f"erode expects a 2-D mask, got {arr.shape}")
    out = ndi.binary_erosion(arr, structure=disk(r))
    return torch.from_numpy(out)


def band_mask(gt: torch.Tensor, k: int) -> torch.Tensor:
    """Band = dilate(gt,k) - erode(gt,k), disk element; k=0 → empty band."""
    if k == 0:
        return torch.zeros(gt.shape[-2:], dtype=torch.bool)
    g = np.asarray(gt.detach().cpu()).astype(bool).squeeze()
    if g.ndim != 2:
        raise ValueError(f"band_mask expects a 2-D mask, got {g.shape}")
    band = ndi.binary_dilation(g, structure=disk(k)) & ~ndi.binary_erosion(g, structure=disk(k))
    return torch.from_numpy(band)


def counts_from_binary(pred: torch.Tensor, gt: torch.Tensor, keep: torch.Tensor | None = None):
    """TP/FP/FN over valid (non-band) pixels; same definitions as ConfusionAccumulator."""
    p = pred.detach().cpu().bool()
    g = gt.detach().cpu().bool()
    if keep is not None:
        p, g = p[keep], g[keep]
    return int((p & g).sum()), int((p & ~g).sum()), int((~p & g).sum())


def iou_from_counts(tp: int, fp: int, fn: int) -> float:
    return tp / (tp + fp + fn) if (tp + fp + fn) else 0.0


def _weights(B, clusters, seed):
    uniq, inv = np.unique(clusters, return_inverse=True)
    rng = np.random.default_rng(seed)
    W = rng.multinomial(len(uniq), np.ones(len(uniq)) / len(uniq), size=B)
    return W, inv, len(uniq)


def _pooled(W, inv, ncl, values):
    per_cluster = np.bincount(inv, weights=np.asarray(values, dtype=float), minlength=ncl)
    return W @ per_cluster


def cluster_bootstrap(tile_counts: dict, clusters, B: int = 1000, seed: int = 0):
    """Paired cluster bootstrap of pooled IoU. tile_counts: dict condition -> (tp,fp,fn)."""
    W, inv, ncl = _weights(B, clusters, seed)
    out = {}
    for c, (tp, fp, fn) in tile_counts.items():
        t, f, n = (_pooled(W, inv, ncl, v) for v in (tp, fp, fn))
        vals = np.divide(t, t + f + n, out=np.zeros_like(t), where=(t + f + n) > 0)
        out[c] = np.percentile(vals, [2.5, 97.5]).tolist()
    return out


def paired_delta_ci(tile_counts_a, tile_counts_b, clusters, B: int = 1000, seed: int = 0):
    """95% percentile CI of paired IoU delta (condition a - b), same clusters drawn."""
    W, inv, ncl = _weights(B, clusters, seed)
    vals = []
    for counts in (tile_counts_a, tile_counts_b):
        t, f, n = (_pooled(W, inv, ncl, v) for v in counts[:3])
        vals.append(np.divide(t, t + f + n, out=np.zeros_like(t), where=(t + f + n) > 0))
    return np.percentile(vals[0] - vals[1], [2.5, 97.5]).tolist()


def fraction_recovered(iou_after: float, iou_cross: float, iou_in: float, guard: float = 0.02):
    denom = iou_in - iou_cross
    if abs(denom) < guard:
        return "n/a (drop too small)", 0.0
    frac = (iou_after - iou_cross) / denom
    if frac < 0:
        return "n/a (drop too small)", 0.0
    return round(float(frac), 4), float(iou_after - iou_cross)
