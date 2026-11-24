#!/usr/bin/env bash
# Image check, candidate second look (tune lists only): second-look scores of the given score files, one at a time
# with a pause, GPU through the main repository's gpu_lock.sh (shared), 2 threads, nice 10.
#   NMAX=300 bash scripts/aerial/ic_second_runs.sh ic-scores-h1000-tune-B12.5km-P5-dircd12k-g512-s0-gpu05.npz ...
set -euo pipefail
cd "$(dirname "$0")/../.."
LOG=/home/leonard/git/ellipse-recog/data/work/demos/aerial/imgcheck/logs
LOCK=/home/leonard/git/ellipse-recog/scripts/tools/gpu_lock.sh
for f in "$@"; do
  case "$f" in *report*) echo "refused: $f is a report list" >&2; exit 2 ;; esac
  OMP_NUM_THREADS=2 nice -n 10 "$LOCK" shared scripts/tools/mem_run.sh 8 env -u PYTHONPATH uv run python \
    scripts/aerial/ic_second.py score --scores "$f" --nmax "${NMAX:-300}" > "$LOG/second-${f%.npz}.log" 2>&1
  tail -1 "$LOG/second-${f%.npz}.log"
  timeout 30 tail -f /dev/null || true
done
