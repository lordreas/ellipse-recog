#!/usr/bin/env bash
# Dims study: the vote test of 3 points + 3 directions over metric tolerance and direction tolerance (take 8, cap
# 1,024): bash scripts/aerial/dm_tol.sh
set -u
root="$(cd "$(dirname "$0")/../.." && pwd)"
cd "$root"
export WORK_ROOT="${WORK_ROOT:-/home/leonard/git/ellipse-recog/data/work}" PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
lock=/home/leonard/git/ellipse-recog/scripts/tools/gpu_lock.sh
D="$WORK_ROOT/demos/aerial/diag"
run() { scripts/tools/mem_run.sh 4 "$lock" shared env -u PYTHONPATH OMP_NUM_THREADS=1 nice -n 10 \
          .venv/bin/python scripts/aerial/dm_study.py "$@"; }
VT="2.0:10 2.5:10 3.0:10 3.5:10 1.5:15 2.0:15 2.5:15 3.0:15"
run --pass true --fams k3 --variants k3_d3 --vote-tols $VT --gpu-gb 0.8 --tag tl_k3 > "$D/dm_true_tl_k3.log" 2>&1
run --pass chance --fams k3 --variants k3_d3 --vote-tols $VT --qstep 2 --blocks 0 6 12 18 --gpu-gb 0.8 \
  --tag tl_k3 > "$D/dm_chance_tl_k3.log" 2>&1
