#!/usr/bin/env python3
"""Resolution transforms. Native grid is always 512x512; mask is never resampled."""
from __future__ import annotations

import torch
import torch.nn.functional as F

from factor_exp.config import load_config

CFG = load_config()


def _resample(img: torch.Tensor, new_size: int, upsample: str = "bicubic") -> torch.Tensor:
    mode = "area" if new_size < img.shape[-1] else ("bicubic" if upsample == "bicubic" else "bilinear")
    kw = {"antialias": True} if mode in ("bilinear", "bicubic") else {}
    out = F.interpolate(img, size=(new_size, new_size), mode=mode, **kw)
    return out.clamp(0, 1)


class ImageResampler:
    """Resample image (and pad to multiple of 16), then crop+resize logits back."""

    def __init__(self, scale: float, variant: str = "rescale", native: int = 512,
                 pad_multiple: int = 16):
        self.scale = float(scale)
        self.variant = variant
        self.native = int(native)
        self.pad = int(pad_multiple)
        self.size = max(1, round(native * self.scale))

    @property
    def needs_batch1(self) -> bool:
        return True

    def __call__(self, img: torch.Tensor) -> torch.Tensor:
        out = _resample(img, self.size)
        h, w = out.shape[-2:]
        ph = (self.pad - h % self.pad) % self.pad
        pw = (self.pad - w % self.pad) % self.pad
        if ph or pw:
            out = F.pad(out, (0, pw, 0, ph), mode="reflect")
        self._crop = (h, w)
        return out

    def postprocess(self, logits: torch.Tensor) -> torch.Tensor:
        h, w = self._crop
        logits = logits[..., :h, :w]
        return F.interpolate(logits, size=(self.native, self.native),
                             mode="bilinear", align_corners=False)


def roundtrip_resampler(native_gsd: float, target_gsd: float, native: int = 512):
    """Image goes native → target → native before the model (detail only changes)."""
    s = native_gsd / float(target_gsd)

    class _RT(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.needs_batch1 = False

        def forward(self, img):
            small = _resample(img, max(1, round(native * s)))
            return _resample(small, native, upsample="bicubic")

    return _RT()


def rescale(native_gsd: float, target_gsd: float, native: int = 512):
    s = native_gsd / float(target_gsd)
    return ImageResampler(s, variant="rescale", native=native,
                          pad_multiple=CFG["resolution"]["pad_multiple"])
