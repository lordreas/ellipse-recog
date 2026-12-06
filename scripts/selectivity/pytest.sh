#!/usr/bin/env bash
# Tests of this checkout with the main checkout's environment (10 GB limit, shared GPU lock).
set -euo pipefail
cd "$(dirname "$0")/../.."
main="${MAIN_CHECKOUT:-/home/leonard/git/ellipse-recog}"
exec scripts/tools/mem_run.sh 10 "$main/scripts/tools/gpu_lock.sh" shared env -u PYTHONPATH PYTHONPATH="$PWD/src" \
  OMP_NUM_THREADS=4 taskset -c 0-4 "$main/.venv/bin/python" -m pytest -q -p no:cacheprovider "$@"
