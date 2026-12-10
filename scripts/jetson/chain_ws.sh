#!/usr/bin/env bash
# Workstation side of the full-chain bench on the Jetson (docs/jetson_chain.md): one script of scripts/jetson under the
# shared GPU lock, the 10 GB memory limit, 3 processor threads and nice 10 (the workstation limits of the brief).
#   scripts/jetson/chain_ws.sh <log name> <script.py> [args...]
# The code is this worktree's (its venv); data, caches and results are the main checkout's data/work.
set -uo pipefail
MAIN=${MAIN:-/home/leonard/git/ellipse-recog}
HERE="$(cd "$(dirname "$0")/../.." && pwd)"
name="$1"; script="$2"; shift 2
logs="$MAIN/data/work/demos/jetson/chain/logs"
mkdir -p "$logs"
cd "$HERE"
export WORK_ROOT="$MAIN/data/work" BOREAS_ROOT="$MAIN/data/boreas" OMP_NUM_THREADS=3 MKL_NUM_THREADS=3 \
    OPENBLAS_NUM_THREADS=3 BEVPLACE_UPSTREAM="$MAIN/external/bevplace2"
nice -n 10 "$MAIN/scripts/tools/gpu_lock.sh" shared "$MAIN/scripts/tools/mem_run.sh" 10 \
    env -u PYTHONPATH uv run python -u "scripts/jetson/$script" "$@" >> "$logs/$name.log" 2>&1
rc=$?
echo "exit $rc" >> "$logs/$name.log"
tail -n 4 "$logs/$name.log"
exit $rc
