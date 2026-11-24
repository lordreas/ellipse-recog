#!/usr/bin/env bash
# Dims study part C (brief "dims"): neighbours 6, strips of 7, unknown height. One pass kind per call:
#   bash scripts/aerial/dm_partc.sh true|chance
set -u
root="$(cd "$(dirname "$0")/../.." && pwd)"
cd "$root"
export WORK_ROOT="${WORK_ROOT:-/home/leonard/git/ellipse-recog/data/work}" PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
lock=/home/leonard/git/ellipse-recog/scripts/tools/gpu_lock.sh
D="$WORK_ROOT/demos/aerial/diag"
run() { scripts/tools/mem_run.sh 4 "$lock" shared env -u PYTHONPATH OMP_NUM_THREADS=1 nice -n 10 \
          .venv/bin/python scripts/aerial/dm_study.py "$@"; }
P="$1"
if [ "$P" = true ]; then
  run --pass true --fams k3 k4 k2 --take 6 --cap 0 --wide --gpu-gb 0.8 --tag tk_q6m6c0 > "$D/dm_true_tk_q6m6c0.log" 2>&1
  run --pass true --fams k3 k2 k4 --strip 3 --cap 4096 --gpu-gb 0.8 --tag s3_own > "$D/dm_true_s3_own.log" 2>&1
  run --pass true --fams k3s k4s --sim --gpu-gb 0.8 --tag sf_q10 > "$D/dm_true_sf_q10.log" 2>&1
  run --pass true --fams k3s k4s --sim --qscale 1.6 --gpu-gb 0.8 --tag sf_q16 > "$D/dm_true_sf_q16.log" 2>&1
else
  run --pass chance --fams k3 k4 k2 --take 6 --cap 0 --wide --no-votes --qstep 4 --blocks 0 12 24 --gpu-gb 0.8 \
    --tag tk_q6m6c0 > "$D/dm_chance_tk_q6m6c0.log" 2>&1
  run --pass chance --fams k3 k2 k4 --strip 3 --cap 4096 --qstep 4 --blocks 0 6 12 18 --gpu-gb 0.8 \
    --tag s3_own > "$D/dm_chance_s3_own.log" 2>&1
  run --pass chance --fams k4s k3s --sim --qstep 8 --blocks 0 12 --gpu-gb 0.8 --tag sf_q10 > "$D/dm_chance_sf_q10.log" 2>&1
fi
