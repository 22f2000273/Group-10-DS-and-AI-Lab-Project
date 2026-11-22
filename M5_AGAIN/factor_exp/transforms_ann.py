#!/usr/bin/env python3
"""Annotation transforms: shift / erode / dilate (masks only, predictions fixed)."""
from __future__ import annotations

import numpy as np
import torch
from scipy import ndimage as ndi

from factor_exp.metrics_ext import disk


def shift(mask: torch.Tensor, d: int, direction: str) -> torch.Tensor:
    out = torch.zeros_like(mask)
    n, _, h, w = mask.shape
    if direction in ("left", "right"):
        dx = -d if direction == "left" else d
        sx0, sx1 = (0, w - dx) if dx > 0 else (-dx, w)
        dx0, dx1 = (dx, w) if dx > 0 else (0, w + dx)
        out[..., dx0:dx1] = mask[..., sx0:sx1]
    else:
        dy = -d if direction == "up" else d
        sy0, sy1 = (0, h - dy) if dy > 0 else (-dy, h)
        dy0, dy1 = (dy, h) if dy > 0 else (0, h + dy)
        out[..., dy0:dy1, :] = mask[..., sy0:sy1, :]
    return out


def morph(mask: torch.Tensor, r: int, op: str) -> torch.Tensor:
    arr = np.asarray(mask.detach().cpu()).astype(bool).squeeze()
    if arr.ndim != 2:
        raise ValueError(f"morph expects a 2-D mask, got {arr.shape}")
    st = disk(r)
    out = ndi.binary_dilation(arr, structure=st) if op == "dilate" else ndi.binary_erosion(arr, structure=st)
    return torch.from_numpy(out)


class MaskShift:
    def __init__(self, d, direction):
        self.d, self.direction = d, direction

    def __call__(self, mask):
        return shift(mask, self.d, self.direction)


class MaskMorph:
    def __init__(self, r, op):
        self.r, self.op = r, op

    def __call__(self, mask):
        return morph(mask, self.r, self.op)
