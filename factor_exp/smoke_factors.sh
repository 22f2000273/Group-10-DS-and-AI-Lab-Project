#!/bin/bash
# Reduced-grid smoke on toy data (run from repo root)
set -e
cd "$(dirname "$0")/../.."
python3 src/data/make_toy_data.py --out training/factor_isolation/smoke/toy_data --n_train 8 --n_val 4 --n_test 4 --size 256
for ds in whu inria mass; do
  python3 src/evaluation/train.py --data_root training/factor_isolation/smoke/toy_data --train_set "$ds" \
    --out "training/factor_isolation/smoke/toy_runs/unet_${ds}_seed42" --dry_run --seed 42 > "training/factor_isolation/smoke/toy_${ds}.log" 2>&1
done
M5_DATA_ROOT="$PWD/training/factor_isolation/smoke/toy_data" M5_BOOTSTRAP_B=20 M5_SMOKE=1 PYTHONPATH=.:. \
  python3 factor_exp/smoke_factors.py | tee training/factor_isolation/smoke/smoke_run.log
