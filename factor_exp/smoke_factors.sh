#!/bin/bash
# Reduced-grid smoke on toy data (run from repo root)
set -e
cd "$(dirname "$0")/../.."
python3 src/data/make_toy_data.py --out M5_AGAIN/smoke/toy_data --n_train 8 --n_val 4 --n_test 4 --size 256
for ds in whu inria mass; do
  python3 src/evaluation/train.py --data_root M5_AGAIN/smoke/toy_data --train_set "$ds" \
    --out "M5_AGAIN/smoke/toy_runs/unet_${ds}_seed42" --dry_run --seed 42 > "M5_AGAIN/smoke/toy_${ds}.log" 2>&1
done
M5_DATA_ROOT="$PWD/M5_AGAIN/smoke/toy_data" M5_BOOTSTRAP_B=20 M5_SMOKE=1 PYTHONPATH=M5_AGAIN:. \
  python3 M5_AGAIN/factor_exp/smoke_factors.py | tee M5_AGAIN/smoke/smoke_run.log
