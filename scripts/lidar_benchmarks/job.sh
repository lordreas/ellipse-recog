#!/usr/bin/env bash
# One stage-2 job: memory limit (MEM_GB, default 10), cores (CORES, default 0-5: at most 6), GPU lock of the main
# checkout for GPU modes.
#   scripts/lidar_benchmarks/job.sh <log name> cpu|shared|exclusive <python script> [args...]
# Python: the main checkout's environment (env -u PYTHONPATH), or $PY (EgoNN: env/me_gpu).
set -euo pipefail
here="$(cd "$(dirname "$0")" && pwd)"
main="${MAIN_CHECKOUT:-/home/leonard/git/ellipse-recog}"
logs="$main/data/work/demos/lidar_benchmarks/logs"
mkdir -p "$logs"
name="$1"; mode="$2"; shift 2
py="${PY:-$main/.venv/bin/python}"
cd "$here"
h=$((10#$(date +%H)))
if [ -z "${CORES:-}" ] && [ "$h" -ge 8 ] && [ "$h" -lt 20 ]; then CORES=0-3; fi     # day: the user works, 4 cores
run=("$main/scripts/tools/mem_run.sh" "${MEM_GB:-10}" env -u PYTHONPATH OMP_NUM_THREADS="${OMP_NUM_THREADS:-4}"
     taskset -c "${CORES:-0-5}" "$py" "$@")
case "$mode" in
  cpu) "${run[@]}" > "$logs/$name.log" 2>&1 ;;
  shared|exclusive) "$main/scripts/tools/gpu_lock.sh" "$mode" "${run[@]}" > "$logs/$name.log" 2>&1 ;;
  *) echo "mode: cpu|shared|exclusive" >&2; exit 2 ;;
esac
tail -n 2 "$logs/$name.log"
