#!/usr/bin/env bash
# Our frozen reference on a C3 pair (GPU, shared lock of the main checkout, so that worktrees share one lock).
#   bash scripts/commerge/cm_ours.sh <map session> <query session>
set -euo pipefail
cd "$(dirname "$0")/../.."
LOCK=/home/leonard/git/ellipse-recog/scripts/tools/gpu_lock.sh
export WORK_ROOT=${WORK_ROOT:-/home/leonard/git/ellipse-recog/data/work}
export BOREAS_ROOT=${BOREAS_ROOT:-/home/leonard/git/ellipse-recog/data/boreas}
"$LOCK" shared scripts/tools/mem_run.sh 10 env -u PYTHONPATH uv run --no-sync python scripts/commerge/mcd_run.py \
  ours --map "$1" --query "$2" --gpu-gb 4
