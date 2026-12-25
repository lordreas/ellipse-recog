#!/usr/bin/env bash
# Odometry variants on the development drives (docs/runtime_engine.md section 5): two chains of one thread each.
# Road Trip short road (9 drives, all scans), the 4 Glen Shields development drives (first 2,500 scans each),
# KITTI 09 (all), NCLT 2012-05-26 (first 4,000 scans, as docs/odo_fix.md). Processor only.
set -u
W="$(cd "$(dirname "$0")/../.." && pwd)"
M=/home/leonard/git/ellipse-recog
export ODO_THREADS=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
V=ds0.5_it30,ds0.75_it30,ds0.5_it30_nn10,ds0.5_it30_sk2,ds0.75_it30_sk2
py() { "$M/scripts/tools/mem_run.sh" 2.5 env -u PYTHONPATH PYTHONPATH="$W/src" "$M/.venv/bin/python" "$W/scripts/runtime_engine/odo_var.py" run "$@"; }
(
for q in 2024-12-04-14-34 2024-12-04-14-38 2024-12-04-14-44 2024-12-04-14-50 2024-12-04-14-59 \
         2024-12-04-15-04 2024-12-04-15-10 2024-12-04-15-19 2024-12-04-15-24; do py rt $q --variants Astored,$V; done
py kitti 09 --variants ds0.25_it30,$V
) &
(
py nclt 2012-05-26 --n 4000 --variants ds0.25_it30,$V
py rt 2024-12-10-12-07 --n 2500 --variants Astored,$V
for q in 2024-12-03-10-24 2025-02-15-16-58 2025-09-22-13-16; do py rt $q --n 2500 --variants ds0.25_it30,$V; done
) &
wait
echo ODO DEV DONE
