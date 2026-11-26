#!/usr/bin/env python3
"""Plain pytest asserts for factor_exp (no mocks of scoring — real functions)."""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest
import torch
from torch.utils.data import DataLoader

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT.parent))
sys.path.insert(0, str(ROOT))

from factor_exp import metrics_ext, transforms_ann, transforms_app, transforms_res  # noqa: E402
from factor_exp.config import load_config  # noqa: E402
from factor_exp.runner import evaluate_condition  # noqa: E402
from src.evaluation.evaluate import evaluate_model  # noqa: E402
from src.evaluation.metrics import ConfusionAccumulator  # noqa: E402

CFG = load_config()


class Tiny:
    def __len__(self):
        return 2

    def __getitem__(self, i):
        img = torch.zeros(3, 64, 64) if i == 0 else torch.ones(3, 64, 64) * 0.5
        msk = torch.zeros(1, 64, 64)
        msk[0, 10:30, 10:30] = 1 if i == 0 else 0
        return {"image": img, "mask": msk, "name": f"t{i}"}


def test_identity_reproduces_evaluate_model():
    torch.manual_seed(0)
    model = torch.nn.Sequential(torch.nn.Conv2d(3, 1, 1)).eval()
    ld = DataLoader(Tiny(), batch_size=2, shuffle=False)
    ref = evaluate_model(model, ld, torch.device("cpu"))
    acc = ConfusionAccumulator()
    for b in ld:
        acc.update(model(b["image"]), b["mask"], threshold=0.5)
    assert abs(acc.compute()["iou"] - ref["iou"]) < 1e-12


def test_rescale_shape_logic():
    for s in (0.3, 0.6, 1.0, 3.33):
        r = transforms_res.ImageResampler(s, native=512, pad_multiple=16)
        img = torch.rand(1, 3, 512, 512)
        padded = r(img)
        assert padded.shape[-1] % 16 == 0 and padded.shape[-2] % 16 == 0
        logits = torch.randn(1, 1, padded.shape[-2], padded.shape[-1])
        assert tuple(r.postprocess(logits).shape) == (1, 1, 512, 512)


def test_roundtrip_at_native_gsd_is_identity():
    tx = transforms_res.roundtrip_resampler(0.3, 0.3)
    img = torch.rand(1, 3, 512, 512)
    assert torch.allclose(tx(img), img, atol=1e-6)


def test_shift_rectangle_expected_iou():
    m = torch.zeros(1, 1, 64, 64, dtype=torch.bool)
    m[0, 0, 20:40, 20:40] = 1
    sh = transforms_ann.shift(m, 5, "right")
    inter, disp = 15 * 20, 5 * 20
    assert abs(metrics_ext.iou_from_counts(inter, disp, disp) - 0.6) < 1e-12


def test_erode_dilate_square():
    m = torch.zeros(1, 1, 64, 64, dtype=torch.bool)
    m[0, 0, 20:40, 20:40] = 1
    assert int(transforms_ann.morph(m, 1, "erode").sum()) == 18 * 18
    assert int(m.sum()) < int(transforms_ann.morph(m, 1, "dilate").sum())


def test_band_width_square():
    m = torch.zeros(1, 1, 64, 64, dtype=torch.bool)
    m[0, 0, 20:40, 20:40] = 1
    band = metrics_ext.band_mask(m[0], 1)
    assert int(band.sum()) == int(metrics_ext.dilate(m[0], 1, "disk").sum()) - int(metrics_ext.erode(m[0], 1).sum())
    assert int(metrics_ext.band_mask(m[0], 0).sum()) == 0


def test_boundary_dilate_both_iou():
    m = torch.zeros(1, 1, 64, 64, dtype=torch.bool)
    m[0, 0, 20:40, 20:40] = 1
    s = transforms_ann.shift(m, 2, "right")
    dp, dg = metrics_ext.dilate(m[0], 2, "3x3"), metrics_ext.dilate(s[0], 2, "3x3")
    tp, fp, fn = metrics_ext.counts_from_binary(dp, dg)
    assert metrics_ext.iou_from_counts(tp, fp, fn) > metrics_ext.iou_from_counts(
        *metrics_ext.counts_from_binary(m[0], s[0]))


def test_band_k0_equals_ordinary():
    p = torch.zeros(1, 1, 32, 32, dtype=torch.bool)
    g = p.clone(); g[0, 0, 5:10, 5:10] = 1
    assert not metrics_ext.band_mask(g[0], 0).any()
    assert metrics_ext.counts_from_binary(p[0], g[0]) == metrics_ext.counts_from_binary(
        p[0][0][~metrics_ext.band_mask(g[0], 0)], g[0][0][~metrics_ext.band_mask(g[0], 0)])


def test_appearance_identities_and_range():
    x = torch.rand(2, 3, 32, 32)
    assert torch.allclose(transforms_app.brightness(x, 1.0), x)
    assert torch.allclose(transforms_app.contrast(x, 1.0), x, atol=1e-6)
    assert torch.allclose(transforms_app.gamma(x, 1.0), x)
    for out in (transforms_app.brightness(x, 1.3), transforms_app.contrast(x, 0.7),
                transforms_app.gamma(x, 1.4), transforms_app.cast(x, (1.1, 1, 0.9))):
        assert out.min() >= 0 and out.max() <= 1


def test_stats_self_match_near_identity():
    x = torch.rand(3, 32, 32) * 0.5 + 0.25
    mean = x.mean((1, 2)).numpy(); std = x.std((1, 2), unbiased=False).numpy()
    out = transforms_app.mean_std_match(x[None], mean, std)
    assert torch.allclose(out[0], x, atol=1e-5)
    cdfs = [metrics_ext_np_cdf(x[c].numpy()) for c in range(3)]
    h = transforms_app.histogram_match(x[None], cdfs)
    assert torch.allclose(h[0], x, atol=2e-2)


def metrics_ext_np_cdf(arr):
    h, _ = np.histogram(arr.ravel(), bins=256, range=(0, 1))
    c = h.cumsum().astype(float); c /= c[-1]
    return c


def test_bootstrap_identical_zero_ci():
    counts = {"a": (np.ones(10), np.zeros(10), np.zeros(10)),
              "b": (np.ones(10), np.zeros(10), np.zeros(10))}
    ci = metrics_ext.paired_delta_ci(counts["a"], counts["b"], np.arange(10), B=100, seed=0)
    assert abs(ci[0]) < 1e-12 and abs(ci[1]) < 1e-12


def test_fraction_guard():
    assert metrics_ext.fraction_recovered(0.405, 0.4, 0.405)[0] == "n/a (drop too small)"
    assert metrics_ext.fraction_recovered(0.45, 0.4, 0.5)[0] == 0.5
