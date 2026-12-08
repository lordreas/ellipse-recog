#!/usr/bin/env bash
# One job of the runtime study (docs/runtime_cuda.md section 10): memory limit 10 GB, the GPU lock of the main checkout.
#   scripts/runtime/run.sh shared|exclusive <log name> <python script relative to the repo> [args...]
# Logs: <main>/data/work/demos/runtime/logs/<name>.log
set -euo pipefail
here="$(cd "$(dirname "$0")/../.." && pwd)"
main="${MAIN_CHECKOUT:-/home/leonard/git/ellipse-recog}"
mode="$1"; name="$2"; shift 2
logs="$main/data/work/demos/runtime/logs"
mkdir -p "$logs"
cd "$here"
export WORK_ROOT="$main/data/work"
"$main/scripts/tools/gpu_lock.sh" "$mode" "$main/scripts/tools/mem_run.sh" "${MEM_GB:-10}" \
    env -u PYTHONPATH OMP_NUM_THREADS="${OMP_NUM_THREADS:-4}" uv run python "$@" > "$logs/$name.log" 2>&1
tail -n 3 "$logs/$name.log"
