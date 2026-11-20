#!/usr/bin/env bash
# Repeat the aerial demo from the bag to the figures (MARS-LVIG AMtown01). Read-only on the bag.
#   scripts/aerial/run_all.sh            # everything
# Steps: index the bag, frame table, mount angle, drone front-end (GPU), diagnosis, engine runs, figures.
# The split (configs/aerial/split.toml) is fixed and is not rewritten. Times are "under load" unless the machine
# is idle.
set -euo pipefail
cd "$(dirname "$0")/../.."
export WORK_ROOT=${WORK_ROOT:-/home/leonard/git/ellipse-recog/data/work}
LOCK=/home/leonard/git/ellipse-recog/scripts/tools/gpu_lock.sh
PY="env -u PYTHONPATH HF_HUB_OFFLINE=1 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True OMP_NUM_THREADS=3 nice -n 10 uv run python"
MEM="scripts/tools/mem_run.sh"

$MEM 4 $PY scripts/aerial/bag_index.py
$MEM 6 $PY scripts/aerial/frames.py
$MEM 6 $PY scripts/aerial/calib_mount.py "$(python3 -c "import json;print(json.load(open('$WORK_ROOT/demos/aerial/calib_mount.json'))['phi_rad'])")" 20
$LOCK shared $MEM 8 $PY scripts/aerial/drone_frontend.py
$MEM 8 $PY scripts/aerial/overlay_truth.py
bash scripts/aerial/experiments.sh
