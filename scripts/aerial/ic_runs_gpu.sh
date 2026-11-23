#!/usr/bin/env bash
# Image check with the GPU batch scorer (the same score as ic_runs.sh; imgcheck.GpuScorer), one file after the other.
#   bash scripts/aerial/ic_runs_gpu.sh <tag> <N> <file id> [...]   e.g.  bash scripts/aerial/ic_runs_gpu.sh gpu05 1000 \
#        hyp1000-pc-tune-B24.8km-P5o200-dir-g512-s0         (file results/pc-<file id>.npz)
# GPU below 6 GB through the main repository's gpu_lock.sh (shared), 2 threads, nice 10, 8 GB host memory.
set -euo pipefail
cd "$(dirname "$0")/../.."
tag="$1"; N="$2"; shift 2
RES=/home/leonard/git/ellipse-recog/data/work/demos/aerial/results
LOG=/home/leonard/git/ellipse-recog/data/work/demos/aerial/imgcheck/logs
LOCK=/home/leonard/git/ellipse-recog/scripts/tools/gpu_lock.sh
mkdir -p "$LOG"
for id in "$@"; do
  OMP_NUM_THREADS=2 nice -n 10 "$LOCK" shared scripts/tools/mem_run.sh 8 env -u PYTHONPATH uv run python \
    scripts/aerial/ic_score.py --hyp "$RES/pc-$id.npz" --tag "$tag" --gpu --threads 2 --N "$N" > "$LOG/$tag-$id.log" 2>&1
  tail -1 "$LOG/$tag-$id.log"
done
