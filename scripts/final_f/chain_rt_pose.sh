#!/usr/bin/env bash
# Road Trip summer loops, accumulated query with the A odometry, run again with the answer pose in the rows
# (docs/proof/final_rescored.md section 3.3; 2026-12-30). Same producer (ff_rt.py acc, which now also writes `est`),
# same map files, map statistics and A odometry as the stored rows of final_f/rt_acc/; output to a separate folder.
set -u
cd "$(dirname "$0")/../.."
MAIN=/home/leonard/git/ellipse-recog
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 NUMBA_NUM_THREADS=1   # as chain_rt.sh
P=${P:-/media/leonard/T9/ellipse-recog/final_rescored/rt_acc_pose}
mkdir -p $P/rt_acc $P/rt_stats
for k in rt_l0718_map rt_l0806_map; do cp -n $MAIN/data/work/demos/final_f/rt_stats/${k}_f3_accrw.npz $P/rt_stats/; done
run() {
  $MAIN/scripts/tools/gpu_lock.sh shared scripts/tools/mem_run.sh ${GB:-6} env -u PYTHONPATH \
    uv run --project $MAIN python -c "import sys; sys.argv = ['ff_rt.py', 'acc', '$1', '$2']; sys.path.insert(0, 'scripts/final_f')
import ff_rt; from pathlib import Path; ff_rt.OUT = Path('$P'); ff_rt.main()"
}
for q in 2025-07-18-10-33 2025-07-18-11-00 2025-07-18-11-25 2025-07-18-11-53; do run l0718 $q; done
for q in 2025-08-06-07-05 2025-08-06-07-41 2025-08-06-08-35 2025-08-06-10-48 2025-08-06-11-32 2025-08-06-12-20; do run l0806 $q; done
echo CHAIN_RT_POSE_DONE
