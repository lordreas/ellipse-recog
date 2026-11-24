#!/usr/bin/env bash
# Dims study: vote rules of the corners (the lead's question, 2026-11-24 23:40). One construction per call:
#   bash scripts/aerial/dm_rules.sh k3    (3 points + 3 directions, cap 1,024)
#   bash scripts/aerial/dm_rules.sh k4    (4 points + 4 directions, no cap)
set -u
root="$(cd "$(dirname "$0")/../.." && pwd)"
cd "$root"
export WORK_ROOT="${WORK_ROOT:-/home/leonard/git/ellipse-recog/data/work}" PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
lock=/home/leonard/git/ellipse-recog/scripts/tools/gpu_lock.sh
D="$WORK_ROOT/demos/aerial/diag"
run() { scripts/tools/mem_run.sh 4 "$lock" shared env -u PYTHONPATH OMP_NUM_THREADS=1 nice -n 10 \
          .venv/bin/python scripts/aerial/dm_study.py "$@"; }
if [ "$1" = k3 ]; then
  A=(--fams k3 --variants k3_d3 --rules k3_d3:2.5:10 k3_d3:3.0:15 --cap 1024)
  tag=rl_k3
else
  A=(--fams k4 --variants k4_d4 --rules k4_d4:2.5:10 k4_d4:3.0:15 k4_d4:4.0:10 --cap 0 --wide)
  tag=rl_k4c0
fi
run --pass true "${A[@]}" --gpu-gb 0.8 --tag "$tag" > "$D/dm_true_$tag.log" 2>&1
run --pass chance "${A[@]}" --qstep 2 --blocks 0 6 12 18 --gpu-gb 0.8 --tag "$tag" > "$D/dm_chance_$tag.log" 2>&1
