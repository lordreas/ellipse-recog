#!/usr/bin/env bash
# L3 (agent "litideas"): match vectors at the refined poses of the second check, then the log-odds evaluation.
# Usage: bash scripts/aerial/li_l3_runs.sh <radius m> [<radius m> ...]
set -euo pipefail
cd "$(dirname "$0")/../.."
export WORK_ROOT=/home/leonard/git/ellipse-recog/data/work OMP_NUM_THREADS=1
LOG=$WORK_ROOT/demos/aerial/cache/litideas/logs
mkdir -p "$LOG"
M="nice -n 10 scripts/tools/mem_run.sh 6 env -u PYTHONPATH uv run python"
for r in "$@"; do
  for s in tk2460-t12-s0-rts tk2460-t12-s0-nim-rts; do
    $M scripts/aerial/li_l3.py --stats "$s" --r "$r" --workers 1 > "$LOG/l3-$s-r$r.log" 2>&1
  done
  $M scripts/aerial/li_l3_eval.py --r "$r" > "$LOG/l3-eval-r$r.log" 2>&1
done
