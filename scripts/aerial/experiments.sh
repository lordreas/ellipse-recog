#!/usr/bin/env bash
# Diagnosis, engine runs and figures of the aerial demo (after scripts/aerial/run_all.sh has built the caches).
set -euo pipefail
cd "$(dirname "$0")/../.."
export WORK_ROOT=${WORK_ROOT:-/home/leonard/git/ellipse-recog/data/work}
LOCK=/home/leonard/git/ellipse-recog/scripts/tools/gpu_lock.sh
PY="env -u PYTHONPATH HF_HUB_OFFLINE=1 OMP_NUM_THREADS=3 nice -n 10 uv run python"
MEM="scripts/tools/mem_run.sh"
# filled in as the experiments are fixed (see docs/aerial_satellite.md section 8)
