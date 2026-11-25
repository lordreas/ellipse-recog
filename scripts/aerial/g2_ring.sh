#!/usr/bin/env bash
# Ring uniqueness of the best hypotheses (g2_ring.py) for the four tune lists of one map size.
#   bash scripts/aerial/g2_ring.sh [tk2460] [rts]
set -euo pipefail
SIZE=${1:-tk2460}
V=${2:-rts}
export WORK_ROOT=/home/leonard/git/ellipse-recog/data/work
M="scripts/tools/mem_run.sh 10 env -u PYTHONPATH uv run python"
for n in "${SIZE}-t12-s0:0" "${SIZE}-t12-s0-nim:0" "${SIZE}s-t12-s3:3" "${SIZE}s-t12-s3-nim:3"; do
  IFS=: read -r name strip <<< "$n"
  OMP_NUM_THREADS=1 nice -n 10 $M scripts/aerial/g2_ring.py --name "${name}-${V}" --strip "$strip"
done
