#!/usr/bin/env bash
# L1 (agent "litideas"): evaluation of the second check on the scan lists (li_eval.py g2), for several areas.
# Usage: bash scripts/aerial/li_check_eval.sh <scan tag> <area> [<area> ...]
set -euo pipefail
cd "$(dirname "$0")/../.."
export WORK_ROOT=/home/leonard/git/ellipse-recog/data/work OMP_NUM_THREADS=1
tag="$1"; shift
LOG=$WORK_ROOT/demos/aerial/cache/litideas/logs
for area in "$@"; do
  scripts/tools/mem_run.sh 4 env -u PYTHONPATH uv run python scripts/aerial/li_eval.py g2 \
    --name "li-scan-$tag-$area-s0-rts" > "$LOG/check-eval-$tag-$area.log" 2>&1
  grep -v Warn "$LOG/check-eval-$tag-$area.log"
done
