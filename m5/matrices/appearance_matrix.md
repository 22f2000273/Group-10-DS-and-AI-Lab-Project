# M5 Phase 2 — appearance sensitivity (all 9 train-test pairs)

Every score: IoU BEFORE, IoU AFTER, change in percentage points, precision and recall AFTER. Threshold 0.5, model frozen, one factor at a time.

## Per-pair, per-level results

| train | test | level | IoU before | IoU after | Δ pp | precision after | recall after |
|---|---|---|---|---|---|---|---|
| mass | whu | brightness_0.75 | 0.5687 | 0.5603 | -0.84 | 0.6157 | 0.8618 |
| mass | whu | brightness_1.25 | 0.5687 | 0.5019 | -6.69 | 0.5477 | 0.8570 |
| mass | whu | contrast_0.75 | 0.5687 | 0.5277 | -4.10 | 0.6282 | 0.7674 |
| mass | whu | contrast_1.25 | 0.5687 | 0.5661 | -0.27 | 0.6103 | 0.8865 |
| mass | whu | saturation_0.5 | 0.5687 | 0.5084 | -6.03 | 0.5427 | 0.8897 |
| mass | whu | saturation_1.5 | 0.5687 | 0.5538 | -1.49 | 0.6420 | 0.8014 |
| mass | inria | brightness_0.75 | 0.1995 | 0.1882 | -1.13 | 0.3246 | 0.3092 |
| mass | inria | brightness_1.25 | 0.1995 | 0.2227 | +2.32 | 0.5985 | 0.2619 |
| mass | inria | contrast_0.75 | 0.1995 | 0.1356 | -6.39 | 0.3000 | 0.1984 |
| mass | inria | contrast_1.25 | 0.1995 | 0.2843 | +8.48 | 0.5864 | 0.3556 |
| mass | inria | saturation_0.5 | 0.1995 | 0.2018 | +0.23 | 0.3276 | 0.3444 |
| mass | inria | saturation_1.5 | 0.1995 | 0.1780 | -2.15 | 0.6113 | 0.2008 |
| mass | mass | brightness_0.75 | 0.6665 | 0.6255 | -4.10 | 0.7129 | 0.8362 |
| mass | mass | brightness_1.25 | 0.6665 | 0.6544 | -1.21 | 0.7962 | 0.7861 |
| mass | mass | contrast_0.75 | 0.6665 | 0.6147 | -5.18 | 0.7290 | 0.7967 |
| mass | mass | contrast_1.25 | 0.6665 | 0.6642 | -0.23 | 0.7820 | 0.8151 |
| mass | mass | saturation_0.5 | 0.6665 | 0.6148 | -5.17 | 0.6906 | 0.8485 |
| mass | mass | saturation_1.5 | 0.6665 | 0.6536 | -1.29 | 0.8092 | 0.7726 |
| whu | whu | brightness_0.75 | 0.8624 | 0.8087 | -5.37 | 0.8914 | 0.8971 |
| whu | whu | brightness_1.25 | 0.8624 | 0.7601 | -10.23 | 0.8471 | 0.8810 |
| whu | whu | contrast_0.75 | 0.8624 | 0.7834 | -7.91 | 0.9106 | 0.8486 |
| whu | whu | contrast_1.25 | 0.8624 | 0.8430 | -1.94 | 0.9118 | 0.9179 |
| whu | whu | saturation_0.5 | 0.8624 | 0.8447 | -1.77 | 0.9140 | 0.9177 |
| whu | whu | saturation_1.5 | 0.8624 | 0.8539 | -0.85 | 0.9198 | 0.9226 |
| whu | inria | brightness_0.75 | 0.3677 | 0.3331 | -3.46 | 0.7618 | 0.3718 |
| whu | inria | brightness_1.25 | 0.3677 | 0.3353 | -3.24 | 0.5761 | 0.4451 |
| whu | inria | contrast_0.75 | 0.3677 | 0.2313 | -13.64 | 0.6443 | 0.2652 |
| whu | inria | contrast_1.25 | 0.3677 | 0.4124 | +4.47 | 0.7026 | 0.4996 |
| whu | inria | saturation_0.5 | 0.3677 | 0.3658 | -0.18 | 0.6644 | 0.4488 |
| whu | inria | saturation_1.5 | 0.3677 | 0.3622 | -0.55 | 0.7209 | 0.4212 |
| whu | mass | brightness_0.75 | 0.3959 | 0.2807 | -11.52 | 0.6685 | 0.3261 |
| whu | mass | brightness_1.25 | 0.3959 | 0.3617 | -3.42 | 0.7656 | 0.4067 |
| whu | mass | contrast_0.75 | 0.3959 | 0.3726 | -2.33 | 0.6572 | 0.4625 |
| whu | mass | contrast_1.25 | 0.3959 | 0.3504 | -4.55 | 0.7687 | 0.3917 |
| whu | mass | saturation_0.5 | 0.3959 | 0.3520 | -4.39 | 0.7408 | 0.4014 |
| whu | mass | saturation_1.5 | 0.3959 | 0.3790 | -1.70 | 0.7765 | 0.4253 |
| inria | whu | brightness_0.75 | 0.6969 | 0.7040 | +0.71 | 0.7637 | 0.9002 |
| inria | whu | brightness_1.25 | 0.6969 | 0.5942 | -10.27 | 0.6479 | 0.8775 |
| inria | whu | contrast_0.75 | 0.6969 | 0.7067 | +0.98 | 0.7747 | 0.8895 |
| inria | whu | contrast_1.25 | 0.6969 | 0.6314 | -6.55 | 0.6926 | 0.8773 |
| inria | whu | saturation_0.5 | 0.6969 | 0.6937 | -0.32 | 0.7500 | 0.9023 |
| inria | whu | saturation_1.5 | 0.6969 | 0.6067 | -9.01 | 0.6806 | 0.8483 |
| inria | inria | brightness_0.75 | 0.7169 | 0.6971 | -1.98 | 0.8510 | 0.7940 |
| inria | inria | brightness_1.25 | 0.7169 | 0.6855 | -3.14 | 0.8171 | 0.8097 |
| inria | inria | contrast_0.75 | 0.7169 | 0.7057 | -1.11 | 0.8568 | 0.8000 |
| inria | inria | contrast_1.25 | 0.7169 | 0.7092 | -0.76 | 0.8451 | 0.8152 |
| inria | inria | saturation_0.5 | 0.7169 | 0.7148 | -0.21 | 0.8304 | 0.8369 |
| inria | inria | saturation_1.5 | 0.7169 | 0.6926 | -2.43 | 0.8577 | 0.7825 |
| inria | mass | brightness_0.75 | 0.3053 | 0.3074 | +0.21 | 0.6189 | 0.3791 |
| inria | mass | brightness_1.25 | 0.3053 | 0.2998 | -0.55 | 0.6353 | 0.3621 |
| inria | mass | contrast_0.75 | 0.3053 | 0.3589 | +5.36 | 0.6284 | 0.4556 |
| inria | mass | contrast_1.25 | 0.3053 | 0.2686 | -3.67 | 0.6605 | 0.3116 |
| inria | mass | saturation_0.5 | 0.3053 | 0.3303 | +2.50 | 0.5729 | 0.4382 |
| inria | mass | saturation_1.5 | 0.3053 | 0.2687 | -3.66 | 0.7124 | 0.3014 |

## After-IoU matrices by level (rows = train, columns = test)

### brightness_0.75

| train\test | whu | inria | mass |
|---|---|---|---|
| mass | 0.5603 | 0.1882 | 0.6255 |
| whu | 0.8087 | 0.3331 | 0.2807 |
| inria | 0.7040 | 0.6971 | 0.3074 |

### brightness_1.25

| train\test | whu | inria | mass |
|---|---|---|---|
| mass | 0.5019 | 0.2227 | 0.6544 |
| whu | 0.7601 | 0.3353 | 0.3617 |
| inria | 0.5942 | 0.6855 | 0.2998 |

### contrast_0.75

| train\test | whu | inria | mass |
|---|---|---|---|
| mass | 0.5277 | 0.1356 | 0.6147 |
| whu | 0.7834 | 0.2313 | 0.3726 |
| inria | 0.7067 | 0.7057 | 0.3589 |

### contrast_1.25

| train\test | whu | inria | mass |
|---|---|---|---|
| mass | 0.5661 | 0.2843 | 0.6642 |
| whu | 0.8430 | 0.4124 | 0.3504 |
| inria | 0.6314 | 0.7092 | 0.2686 |

### saturation_0.5

| train\test | whu | inria | mass |
|---|---|---|---|
| mass | 0.5084 | 0.2018 | 0.6148 |
| whu | 0.8447 | 0.3658 | 0.3520 |
| inria | 0.6937 | 0.7148 | 0.3303 |

### saturation_1.5

| train\test | whu | inria | mass |
|---|---|---|---|
| mass | 0.5538 | 0.1780 | 0.6536 |
| whu | 0.8539 | 0.3622 | 0.3790 |
| inria | 0.6067 | 0.6926 | 0.2687 |

