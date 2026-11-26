#!/usr/bin/env bash
# ds_rs_runs.sh for several test strengths: bash scripts/aerial/ds_rs_sweep.sh <list> <tag prefix> <keep> [<keep> ...]
# (optional: WAIT=<block> waits until the map code build has passed that block)
set -uo pipefail
cd "$(dirname "$0")/../.."
L=$1; T=$2; shift 2
if [ -n "${WAIT:-}" ]; then
  log=${WORK_ROOT:-/home/leonard/git/ellipse-recog/data/work}/demos/aerial/desc/logs/map_cpu.log
  until grep -q "^done in" "$log" || [ "$(tail -n 1 "$log" | awk '{print $2}' | cut -d/ -f1)" -gt "$WAIT" ] 2>/dev/null; do
    sleep 15
  done
fi
for k in "$@"; do
  echo "== $L keep 1/$k"
  bash scripts/aerial/ds_rs_runs.sh "$L" "$k" "$T-k$k" 2>&1 | grep -E "stored|tail_geo|tail_desc|halves|all past|all both"
done
