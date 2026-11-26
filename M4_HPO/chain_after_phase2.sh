#!/bin/bash
cd /home/bcilab/DSAI/repo
export PYTHONPATH=/home/bcilab/DSAI/repo
while ! grep -q PHASE2_COMPLETE M4_HPO/phase2_driver.log 2>/dev/null; do sleep 60; done
echo "[chain] Phase 2 complete; starting Phase 3 $(date)" >> M4_HPO/chain.log
python3 M4_HPO/run_phase3.py > M4_HPO/phase3_driver.log 2>&1
echo "ALL_PHASES_COMPLETE $(date)" > M4_HPO/all_done.txt
