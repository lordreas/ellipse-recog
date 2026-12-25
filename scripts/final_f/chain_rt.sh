#!/usr/bin/env bash
# Third test F on the Road Trip (docs/final_design_f.md): accumulated-row map statistics with the object count, then
# the accumulated query with the A odometry, drive by drive. Usage: chain_rt.sh 1|2 (two disjoint work lists).
set -u
cd "$(dirname "$0")/../.."
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 NUMBA_NUM_THREADS=1
run() { scripts/tools/gpu_lock.sh shared scripts/tools/mem_run.sh ${GB:-4} env -u PYTHONPATH uv run python scripts/final_f/ff_rt.py "$@"; }
D=data/work/demos/final_f/rt_drives.txt
drives() { grep "^$1 " $D | cut -d' ' -f2-; }
if [ "$1" = 1 ]; then
  for r in farm freeway l0718 l0806; do run accstats $r; done
  for r in l1204 freeway farm short; do for q in $(drives $r); do run acc $r $q; done; done
  for q in 2024-12-03-13-13 2024-12-10-12-07 2024-12-10-12-38 2024-12-10-12-56; do run acc glen $q; done
else
  for r in l0718 l0806; do for q in $(drives $r); do run acc $r $q; done; done
  for q in $(drives glen); do run acc glen $q; done
fi
echo CHAIN_RT_DONE $1
