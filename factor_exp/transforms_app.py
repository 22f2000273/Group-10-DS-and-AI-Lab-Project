#!/usr/bin/env python3
"""Appearance transforms on 0-1 float images. Reference stats from TRAIN tiles only."""
from __future__ import annotations

import numpy as np
import torch
import torch.nn.functional as F


def brightness(img, b):
    return (img * float(b)).clamp(0, 1)


def contrast(img, c):
    mu = img.mean(dim=(1, 2, 3), keepdim=True)
    return (mu + float(c) * (img - mu)).clamp(0, 1)


def gamma(img, g):
    return img.clamp(0, 1) ** float(g)


def cast(img, gains):
    g = torch.tensor(gains, dtype=img.dtype, device=img.device).view(1, 3, 1, 1)
    return (img * g).clamp(0, 1)


def mean_std_match(img, mean, std):
    m = torch.as_tensor(mean, dtype=img.dtype, device=img.device).view(1, 3, 1, 1)
    s = torch.as_tensor(std, dtype=img.dtype, device=img.device).view(1, 3, 1, 1)
    cur_m = img.mean(dim=(2, 3), keepdim=True)
    cur_s = img.std(dim=(2, 3), keepdim=True, unbiased=False).clamp_min(1e-6)
    return (m + (img - cur_m) / cur_s * s).clamp(0, 1)


def _cdf(arr, bins=256):
    h, _ = np.histogram(arr.ravel(), bins=bins, range=(0, 1))
    cdf = h.cumsum().astype(float)
    cdf /= max(cdf[-1], 1)
    return cdf


def _match_cdf(values, ref_cdf):
    src = _cdf(values)
    grid = np.linspace(0, 1, len(src))
    u = np.interp(np.clip(values, 0, 1), grid, src)
    idx = np.clip(np.searchsorted(ref_cdf, u, side="left"), 0, len(grid) - 1)
    return grid[idx]


def histogram_match(img, ref_cdfs):
    out = img.clone()
    for c in range(3):
        v = img[:, c].detach().cpu().numpy()
        matched = _match_cdf(v, ref_cdfs[c])
        out[:, c] = torch.from_numpy(matched).to(img.device)
    return out.clamp(0, 1)
