#!/usr/bin/env bash
# Run one baseline job with the memory limit (10 GB) and, for GPU jobs, the GPU lock of the MAIN checkout (the
# lock is shared with the other agents; a worktree copy of gpu_lock.sh would use another lock file).
#   scripts/spires_baselines/job.sh <log name> cpu|shared|exclusive <python script> [args...]
# Python: the main checkout's environment (env -u PYTHONPATH), or $PY (a separate environment of a baseline).
set -euo pipefail
here="$(cd "$(dirname "$0")" && pwd)"
main="${MAIN_CHECKOUT:-/home/leonard/git/ellipse-recog}"
logs="$main/data/work/demos/spires_baselines/logs"
mkdir -p "$logs"
name="$1"; mode="$2"; shift 2
py="${PY:-$main/.venv/bin/python}"
cd "$here"
pre=(); [ -n "${CORES:-}" ] && pre=(taskset -c "$CORES")      # option: CPU cores of the job (KITTI: KISS-Matcher)
run=("$main/scripts/tools/mem_run.sh" "${MEM_GB:-10}" env -u PYTHONPATH OMP_NUM_THREADS="${OMP_NUM_THREADS:-1}" "${pre[@]}" "$py" "$@")
case "$mode" in
  cpu) "${run[@]}" > "$logs/$name.log" 2>&1 ;;
  shared|exclusive) "$main/scripts/tools/gpu_lock.sh" "$mode" "${run[@]}" > "$logs/$name.log" 2>&1 ;;
  *) echo "mode: cpu|shared|exclusive" >&2; exit 2 ;;
esac
tail -n 5 "$logs/$name.log"
