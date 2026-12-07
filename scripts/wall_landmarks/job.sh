#!/usr/bin/env bash
# One job of the wall-landmark study (docs/wall_landmarks.md): 10 GB memory limit, 4 processor threads, the shared GPU
# lock of the main checkout (never the exclusive lock).
#   scripts/wall_landmarks/job.sh <log name> <gpu|cpu> <script.py> [args...]
set -euo pipefail
here="$(cd "$(dirname "$0")" && pwd)"
main="${MAIN_CHECKOUT:-/home/leonard/git/ellipse-recog}"
logs="$main/data/work/demos/wall_landmarks/logs"
mkdir -p "$logs"
name="$1"; mode="$2"; script="$3"; shift 3
export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 NUMEXPR_NUM_THREADS=4
export WORK_ROOT="${WORK_ROOT:-$main/data/work}"     # the shared landmark caches of the main checkout
export SPIRES_ROOT="${SPIRES_ROOT:-$main/data/datasets/oxford_spires}"
path="$here/$script"
[ -f "$path" ] || path="$here/../$script"           # scripts of other folders, e.g. scale_lookup/bench.py
[ -f "$path" ] || path="$script"                    # an absolute path
py=("env" "-u" "PYTHONPATH" "taskset" "-c" "${CORES:-0-3}" "$main/.venv/bin/python" "$path" "$@")
if [ "$mode" = gpu ]; then
  "$here/../tools/mem_run.sh" "${MEM_GB:-10}" "$main/scripts/tools/gpu_lock.sh" shared "${py[@]}" > "$logs/$name.log" 2>&1
else
  "$here/../tools/mem_run.sh" "${MEM_GB:-10}" "${py[@]}" > "$logs/$name.log" 2>&1
fi
echo "exit 0: $logs/$name.log"
