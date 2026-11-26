# Source code — map of this folder

Reusable project code. Experiment records are in `../training/`, model
weights stay on the server in `../runs/`.

## Tree

```
src/
├── __init__.py
├── config.py                  ← shared paths/constants (data root, dataset folders)
│
├── data/
│   ├── __init__.py
│   ├── dataset.py             ← TileDataset + make_loader: reads 512x512 PNG tiles,
│   │                            images scaled to [0,1], masks to {0,1}; test split
│   │                            is never augmented
│   ├── check_data.py          ← verifies dataset/split folders and tile pairing
│   └── make_toy_data.py       ← generates a tiny synthetic dataset for smoke tests
│
├── models/
│   ├── __init__.py
│   └── model.py               ← build_model(): baseline U-Net from scratch
│                                (31,037,633 params) and the smp ResNet-34 variant
│
├── evaluation/
│   ├── __init__.py
│   ├── train.py               ← training loop: AdamW/SGD, cosine schedule, early
│   │                            stopping on val IoU, checkpoints, test evaluation
│   ├── evaluate.py            ← frozen-checkpoint evaluation on one or all datasets
│   ├── metrics.py             ← ConfusionAccumulator: global TP/FP/FN → IoU/F1/
│   │                            precision/recall at threshold 0.5
│   ├── make_matrix.py         ← builds cross-dataset 3x3 IoU and RTD matrices
│   ├── generate_plots.py      ← regenerates the 8 original M4 figures into
│   │                            training/figures/m4/ from saved logs/results
│   └── generate_combined_plots.py ← regenerates the 5 combined figures at the
│                                 root of training/figures/ from all M4/M4HPO logs
│
└── factor_exp/                ← Milestone 5 factor-isolation package (test-time only)
    ├── config.py              ← paths + loader for configs/factors.yaml
    ├── registry.py            ← discovers final baselines and source-image clusters
    ├── runner.py              ← evaluate_condition(): frozen eval + per-tile counts
    ├── transforms_res.py      ← resolution: rescale / round-trip image sampling
    ├── transforms_ann.py      ← annotation: shift / erode / dilate of reference masks
    ├── transforms_app.py      ← appearance: brightness/contrast/gamma/cast/matching
    ├── metrics_ext.py         ← band tolerance, paired cluster bootstrap, recovery
    ├── analyze.py             ← phase-5 tables, CIs, figures
    ├── run_phase0..4_*.py     ← one script per experiment phase
    └── README_factors.md      ← detailed factor-study documentation
```

## Notes
- `train.py` is the only file that trains; factor-isolation code never trains.
- `configs/` holds fixed YAML/JSON settings; `tests/` holds the 24 pytest tests.
- Reserved folders from the course template (`inference/`, `retrieval/`,
  `agents/`, `utils/`) are intentionally absent: no code was written for them;
  having empty placeholder folders was removed in the earlier cleanup.
