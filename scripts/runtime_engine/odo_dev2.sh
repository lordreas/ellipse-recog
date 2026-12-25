#!/usr/bin/env bash
# Second set of odometry variants on the same development drives as odo_dev.sh (one chain, one thread):
# repair A with every second scan (ds0.25_sk2) and 0.5 m voxels with every third scan (ds0.5_sk3).
set -u
W="$(cd "$(dirname "$0")/../.." && pwd)"
M=/home/leonard/git/ellipse-recog
export ODO_THREADS=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
V=ds0.25_it30_sk2,ds0.5_it30_sk3
py() { "$M/scripts/tools/mem_run.sh" 2 env -u PYTHONPATH PYTHONPATH="$W/src" "$M/.venv/bin/python" "$W/scripts/runtime_engine/odo_var.py" run "$@"; }
for q in 2024-12-04-14-34 2024-12-04-14-38 2024-12-04-14-44 2024-12-04-14-50 2024-12-04-14-59 \
         2024-12-04-15-04 2024-12-04-15-10 2024-12-04-15-19 2024-12-04-15-24; do py rt $q --variants $V; done
py nclt 2012-05-26 --n 4000 --variants $V
for q in 2024-12-10-12-07 2024-12-03-10-24 2025-02-15-16-58 2025-09-22-13-16; do py rt $q --n 2500 --variants $V; done
py kitti 09 --variants $V
echo ODO DEV2 DONE
