#!/usr/bin/env bash
# Last GPU runs of the agent "scaling" (docs/sat_scaling.md; TUNE PART ONLY):
#   bash scripts/aerial/sc_chain3.sh   # 128 bins per piece (6 pieces; times of the smaller verification) and batches of
#                                      # 64 on the 4 flight pieces again, at the processor load of the batch-255 run
set -uo pipefail
cd "$(dirname "$0")/../.."
export BOREAS_ROOT=${BOREAS_ROOT:-/home/leonard/git/ellipse-recog/data/boreas}
export WORK_ROOT=${WORK_ROOT:-/home/leonard/git/ellipse-recog/data/work}
LOCK=/home/leonard/git/ellipse-recog/scripts/tools/gpu_lock.sh
L=$WORK_ROOT/demos/aerial/scaling/logs
PY="scripts/tools/mem_run.sh 10 env -u PYTHONPATH uv run python"
$LOCK exclusive $PY scripts/aerial/sc_run.py --tag sc-b128 --B 128 --pieces 44,45,54,55,22,77 --no-orig \
  >> "$L/sc-b128.log" 2>&1
$LOCK exclusive $PY scripts/aerial/sc_run.py --tag sc-b64again --pieces 44,45,54,55 --no-orig >> "$L/sc-b64again.log" 2>&1
