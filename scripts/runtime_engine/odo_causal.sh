#!/usr/bin/env bash
# Causal form (odo_var.py causal) of the variants that register every k-th scan, on all development drives.
set -u
W="$(cd "$(dirname "$0")/../.." && pwd)"
M=/home/leonard/git/ellipse-recog
export OMP_NUM_THREADS=1 KITTI_ROOT=/media/leonard/T9/ellipse-recog/runtime_engine/kitti_copy/dataset
V=ds0.5_it30_sk2,ds0.75_it30_sk2,ds0.25_it30_sk2,ds0.5_it30_sk3
py() { "$M/scripts/tools/mem_run.sh" 2 env -u PYTHONPATH PYTHONPATH="$W/src" "$M/.venv/bin/python" "$W/scripts/runtime_engine/odo_var.py" causal "$@" --variants $V | cut -c1-120; }
for q in 2024-12-04-14-34 2024-12-04-14-38 2024-12-04-14-44 2024-12-04-14-50 2024-12-04-14-59 \
         2024-12-04-15-04 2024-12-04-15-10 2024-12-04-15-19 2024-12-04-15-24 \
         2024-12-10-12-07 2024-12-03-10-24 2025-02-15-16-58 2025-09-22-13-16; do py rt $q & done
py kitti 09 &
py nclt 2012-05-26 &
wait
echo CAUSAL DONE
