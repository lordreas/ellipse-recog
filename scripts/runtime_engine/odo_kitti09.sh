#!/usr/bin/env bash
# KITTI 09 for the odometry variants from a copy of its scans on the T9 (the NAS reads one scan in about 4 s tonight).
set -u
W="$(cd "$(dirname "$0")/../.." && pwd)"
M=/home/leonard/git/ellipse-recog
R=/media/leonard/T9/ellipse-recog/runtime_engine
until grep -q "COPY DONE" $R/kitti_copy.log; do sleep 10; done
export ODO_THREADS=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 KITTI_ROOT=$R/kitti_copy/dataset
"$M/scripts/tools/mem_run.sh" 2.5 env -u PYTHONPATH PYTHONPATH="$W/src" "$M/.venv/bin/python" "$W/scripts/runtime_engine/odo_var.py" \
  run kitti 09 --variants ds0.25_it30,ds0.5_it30,ds0.75_it30,ds0.5_it30_nn10,ds0.5_it30_sk2,ds0.75_it30_sk2,ds0.25_it30_sk2,ds0.5_it30_sk3
echo KITTI09 DONE
