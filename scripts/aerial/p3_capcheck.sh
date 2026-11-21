#!/usr/bin/env bash
# Part 3, TUNE CHECK: what the candidate cap costs on the real larger maps (cap 16M / 64M against the frozen 4M).
#   CAPS="16m 64m" bash scripts/aerial/p3_capcheck.sh 2.5 5
#   CAPS=64m SELECT=cap_random:0.5 TAG=_drop50 bash scripts/aerial/p3_capcheck.sh 5     # stop list 50% (tune check)
set -uo pipefail
cd "$(dirname "$0")/../.."
LOCK=/home/leonard/git/ellipse-recog/scripts/tools/gpu_lock.sh
PY="env -u PYTHONPATH OMP_NUM_THREADS=2 nice -n 10 uv run python"
V=${VARIANT:-d_harris05_d5k_z19}
for K in "$@"; do
  HALF=$(python3 -c "print(int(float('$K') * 1000))")
  for C in ${CAPS:-16m}; do
    for ST in 0 3; do
      $LOCK shared scripts/tools/mem_run.sh ${MEM:-14} $PY scripts/aerial/run.py --part tune --every 1 --debug 20 --variant $V \
        --run-id aerial-tune-B${K}km-tri-cap$C${TAG:-}-s$ST --map big_$V --half $HALF \
        --config configs/aerial/p3_final/tri_harris5k_cap$C.toml --strip $ST \
        --backend cuda_tri --map-select ${SELECT:-cap_random:0.2} > /dev/null 2>&1 || echo "FAILED $K $C $ST"
    done
  done
done
env -u PYTHONPATH uv run python scripts/aerial/summary.py "aerial-tune-B*km-*"
