#!/usr/bin/env bash
# BEVPlace++ forest training, preparation (processor only): image caches of the two training forests, then the
# Karawatha session-pose check (docs/baseline_forest_retrain.md). Run from the repository (worktree) root.
set -uo pipefail
cd "$(dirname "$0")/../.."
export WORK_ROOT=/home/leonard/git/ellipse-recog/data/work BOREAS_ROOT=/home/leonard/git/ellipse-recog/data/boreas
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
T=/home/leonard/git/ellipse-recog/scripts/tools
PY="env -u PYTHONPATH uv run python scripts/baseline_scale/bev_forest_train.py"
for s in wp df; do
  $T/mem_run.sh 10 nice -n 10 $PY images --set $s --workers 4 || echo "images $s failed"
done
OMP_NUM_THREADS=4 $T/mem_run.sh 10 nice -n 10 $PY posecheck || echo "posecheck failed"
