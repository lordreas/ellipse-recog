#!/usr/bin/env bash
# Tune check: the frozen reference with the flight-area map from zoom 19 (the zoom of the larger map).
set -uo pipefail
cd "$(dirname "$0")/../.."
LOCK=/home/leonard/git/ellipse-recog/scripts/tools/gpu_lock.sh
PY="env -u PYTHONPATH OMP_NUM_THREADS=2 nice -n 10 uv run python"
for ST in 0 3; do
  $LOCK shared scripts/tools/mem_run.sh 10 $PY scripts/aerial/sweep.py --base configs/aerial/p3_final/tri_harris5k.toml \
    --variant d_harris05_d5k_z19 --map sat_d_harris05_d5k_z19 --half 650 --strip $ST --tag z19 \
    --backend cuda_tri --map-select cap_random:0.2
done
