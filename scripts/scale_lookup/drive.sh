#!/usr/bin/env bash
# Sequential bench jobs (docs/scale_lookup.md): one job at a time, 12 GB, 5 threads, shared GPU lock.
#   drive.sh <qset> <steps comma> <variants comma> [limit] [tag] [lock]
set -uo pipefail
here="$(cd "$(dirname "$0")" && pwd)"
repo="$(cd "$here/../.." && pwd)"
main="${MAIN_CHECKOUT:-/home/leonard/git/ellipse-recog}"
export WORK_ROOT="$main/data/work"
logs="$main/data/work/demos/scale_lookup/logs"
mkdir -p "$logs"
qs="$1"; steps="$2"; vars="$3"; lim="${4:-0}"; tag="${5:-}"; lock="${6:-shared}"
cd "$repo"
for st in ${steps//,/ }; do
  echo "$(date '+%F %T') start $qs $st" >> "$logs/drive.log"
  "$main/scripts/tools/mem_run.sh" 12 env -u PYTHONPATH OMP_NUM_THREADS=4 taskset -c 0-4 \
    "$main/scripts/tools/gpu_lock.sh" "$lock" uv run python scripts/scale_lookup/bench.py run --qset "$qs" --step "$st" \
    --variants "$vars" --limit "$lim" --tag "$tag" --gpu-gb 8 ${EXTRA:-} >> "$logs/${qs}_${st}${tag}.log" 2>&1
  echo "$(date '+%F %T') end $qs $st: exit $?" >> "$logs/drive.log"
done
