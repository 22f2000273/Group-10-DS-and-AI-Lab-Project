#!/bin/bash
set -u
cd /home/bcilab/DSAI/repo
export PYTHONPATH=/home/bcilab/DSAI/repo
while ! grep -q PHASE1_COMPLETE M4_HPO/phase1_driver.log 2>/dev/null; do sleep 60; done
echo "[chain] Phase 1 complete; starting Phase 2 $(date)"
python3 M4_HPO/run_phase2.py > M4_HPO/phase2_driver.log 2>&1
if ! grep -q PHASE2_COMPLETE M4_HPO/phase2_driver.log; then echo "[chain] Phase 2 FAILED" > M4_HPO/chain_error.txt; exit 1; fi
echo "[chain] Phase 2 complete; starting Phase 3 $(date)"
python3 M4_HPO/run_phase3.py > M4_HPO/phase3_driver.log 2>&1
if ! grep -q PHASE3_COMPLETE M4_HPO/phase3_driver.log; then echo "[chain] Phase 3 FAILED" > M4_HPO/chain_error.txt; exit 1; fi
echo "ALL_PHASES_COMPLETE $(date)" > M4_HPO/all_done.txt
