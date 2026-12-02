#!/usr/bin/env bash
# Workstation side: one script of this folder under the GPU lock and the 10 GB memory limit of the main checkout.
#   scripts/jetson/ws_run.sh shared|exclusive <script.py> [args...]
# MAIN = the main checkout (its lock files, its venv, its data/work); the code is this worktree's.
set -euo pipefail
MAIN=${MAIN:-$HOME/git/ellipse-recog}
HERE="$(cd "$(dirname "$0")" && pwd)"
mode="$1"; script="$2"; shift 2
export WORK_ROOT=${WORK_ROOT:-$MAIN/data/work}
export BOREAS_ROOT=${BOREAS_ROOT:-$MAIN/data/boreas}
export SPIRES_ROOT=${SPIRES_ROOT:-$MAIN/data/datasets/oxford_spires}
exec "$MAIN/scripts/tools/gpu_lock.sh" "$mode" "$MAIN/scripts/tools/mem_run.sh" 10 \
    env -u PYTHONPATH "$MAIN/.venv/bin/python" "$HERE/$script" "$@"
