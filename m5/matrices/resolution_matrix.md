# M5 Phase 2 — resolution sensitivity (all 9 train-test pairs)

Every score: IoU BEFORE, IoU AFTER, change in percentage points, precision and recall AFTER. Threshold 0.5, model frozen, one factor at a time.

Effective resolution: WHU/Inria native 0.3 m → 0.6 m (0.5), 1.2 m (0.25); Mass native 1 m → 2 m (0.5), 4 m (0.25). The 0.25 level brings the 0.3 m datasets to approximately Massachusetts' native resolution.

## Per-pair, per-level results

| train | test | level | IoU before | IoU after | Δ pp | precision after | recall after |
|---|---|---|---|---|---|---|---|
| mass | whu | scale_1.0 | 0.5687 | 0.5687 | +0.00 | 0.6228 | 0.8675 |
| mass | whu | scale_0.5 | 0.5687 | 0.2907 | -27.80 | 0.7148 | 0.3289 |
| mass | whu | scale_0.25 | 0.5687 | 0.1350 | -43.37 | 0.5757 | 0.1499 |
| mass | inria | scale_1.0 | 0.1995 | 0.1995 | +0.00 | 0.4302 | 0.2712 |
| mass | inria | scale_0.5 | 0.1995 | 0.0246 | -17.49 | 0.1132 | 0.0305 |
| mass | inria | scale_0.25 | 0.1995 | 0.0152 | -18.43 | 0.0675 | 0.0192 |
| mass | mass | scale_1.0 | 0.6665 | 0.6665 | +0.00 | 0.7731 | 0.8286 |
| mass | mass | scale_0.5 | 0.6665 | 0.3033 | -36.32 | 0.8385 | 0.3221 |
| mass | mass | scale_0.25 | 0.6665 | 0.0611 | -60.54 | 0.8483 | 0.0618 |
| whu | whu | scale_1.0 | 0.8624 | 0.8624 | +0.00 | 0.9248 | 0.9275 |
| whu | whu | scale_0.5 | 0.8624 | 0.5655 | -29.69 | 0.9233 | 0.5934 |
| whu | whu | scale_0.25 | 0.8624 | 0.2651 | -59.73 | 0.9365 | 0.2700 |
| whu | inria | scale_1.0 | 0.3677 | 0.3677 | +0.00 | 0.6765 | 0.4461 |
| whu | inria | scale_0.5 | 0.3677 | 0.2052 | -16.25 | 0.6546 | 0.2301 |
| whu | inria | scale_0.25 | 0.3677 | 0.1002 | -26.75 | 0.6399 | 0.1061 |
| whu | mass | scale_1.0 | 0.3959 | 0.3959 | +0.00 | 0.7678 | 0.4497 |
| whu | mass | scale_0.5 | 0.3959 | 0.2271 | -16.88 | 0.6487 | 0.2589 |
| whu | mass | scale_0.25 | 0.3959 | 0.0686 | -32.73 | 0.6541 | 0.0711 |
| inria | whu | scale_1.0 | 0.6969 | 0.6969 | +0.00 | 0.7677 | 0.8831 |
| inria | whu | scale_0.5 | 0.6969 | 0.6717 | -2.52 | 0.7588 | 0.8540 |
| inria | whu | scale_0.25 | 0.6969 | 0.4862 | -21.07 | 0.7317 | 0.5917 |
| inria | inria | scale_1.0 | 0.7169 | 0.7169 | +0.00 | 0.8580 | 0.8133 |
| inria | inria | scale_0.5 | 0.7169 | 0.5981 | -11.87 | 0.8435 | 0.6728 |
| inria | inria | scale_0.25 | 0.7169 | 0.3633 | -35.35 | 0.8277 | 0.3931 |
| inria | mass | scale_1.0 | 0.3053 | 0.3053 | +0.00 | 0.6631 | 0.3613 |
| inria | mass | scale_0.5 | 0.3053 | 0.2264 | -7.89 | 0.5019 | 0.2920 |
| inria | mass | scale_0.25 | 0.3053 | 0.1317 | -17.36 | 0.5593 | 0.1469 |

## After-IoU matrices by level (rows = train, columns = test)

### scale_1.0

| train\test | whu | inria | mass |
|---|---|---|---|
| mass | 0.5687 | 0.1995 | 0.6665 |
| whu | 0.8624 | 0.3677 | 0.3959 |
| inria | 0.6969 | 0.7169 | 0.3053 |

### scale_0.5

| train\test | whu | inria | mass |
|---|---|---|---|
| mass | 0.2907 | 0.0246 | 0.3033 |
| whu | 0.5655 | 0.2052 | 0.2271 |
| inria | 0.6717 | 0.5981 | 0.2264 |

### scale_0.25

| train\test | whu | inria | mass |
|---|---|---|---|
| mass | 0.1350 | 0.0152 | 0.0611 |
| whu | 0.2651 | 0.1002 | 0.0686 |
| inria | 0.4862 | 0.3633 | 0.1317 |

