#!/usr/bin/env bash
# One job of the selectivity study: 10 GB memory limit, 5 processor threads, the shared GPU lock of the main checkout.
#   scripts/selectivity/job.sh <log name> <gpu|cpu> <script.py> [args...]
set -euo pipefail
here="$(cd "$(dirname "$0")" && pwd)"
main="${MAIN_CHECKOUT:-/home/leonard/git/ellipse-recog}"
logs="$main/data/work/demos/selectivity/logs"
mkdir -p "$logs"
name="$1"; mode="$2"; script="$3"; shift 3
export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 NUMEXPR_NUM_THREADS=4
export WORK_ROOT="${WORK_ROOT:-$main/data/work}"     # the shared landmark caches of the main checkout
path="$here/$script"
[ -f "$path" ] || path="$here/../$script"           # scripts of other folders, e.g. scale_lookup/bench.py
py=("env" "-u" "PYTHONPATH" "taskset" "-c" "${CORES:-0-4}" "$main/.venv/bin/python" "$path" "$@")
if [ "$mode" = gpux ]; then          # times or memory reported: exclusive GPU lock
  "$here/../tools/mem_run.sh" "${MEM_GB:-10}" "$main/scripts/tools/gpu_lock.sh" exclusive "${py[@]}" > "$logs/$name.log" 2>&1
elif [ "$mode" = gpu ]; then
  "$here/../tools/mem_run.sh" "${MEM_GB:-10}" "$main/scripts/tools/gpu_lock.sh" shared "${py[@]}" > "$logs/$name.log" 2>&1
else
  "$here/../tools/mem_run.sh" "${MEM_GB:-10}" "${py[@]}" > "$logs/$name.log" 2>&1
fi
echo "exit 0: $logs/$name.log"
