#!/usr/bin/env bash
# Road Trip loop 2025-08-06, accumulated query with the A odometry (docs/final_design_f.md section 5): the two drives
# whose A odometry came last (2025-08-06-11-32, 2025-08-06-12-20), then the four stored drives run again into a
# separate folder (check: the re-run equals the stored rows). Usage: chain_rt0806.sh new|check
set -u
cd "$(dirname "$0")/../.."
export OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 NUMBA_NUM_THREADS=2
CHK=${CHK:-/media/leonard/T9/ellipse-recog/rt0806_check}
run() { scripts/tools/gpu_lock.sh shared scripts/tools/mem_run.sh ${GB:-4} env -u PYTHONPATH uv run python "$@"; }
if [ "$1" = new ]; then
  for q in 2025-08-06-11-32 2025-08-06-12-20; do run scripts/final_f/ff_rt.py acc l0806 $q; done
else
  mkdir -p $CHK/rt_acc
  mkdir -p $CHK/rt_stats    # exFAT: no links, so a copy of the map statistics
  cp -n data/work/demos/final_f/rt_stats/rt_l0806_map_f3_accrw.npz $CHK/rt_stats/
  for q in 2025-08-06-07-05 2025-08-06-07-41 2025-08-06-08-35 2025-08-06-10-48; do
    run -c "import sys; sys.argv = ['ff_rt.py', 'acc', 'l0806', '$q']; sys.path.insert(0, 'scripts/final_f')
import ff_rt; from pathlib import Path; ff_rt.OUT = Path('$CHK'); ff_rt.main()"
  done
fi
echo CHAIN_RT0806_DONE $1
