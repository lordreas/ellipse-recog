#!/usr/bin/env bash
# BEVPlace++ forest stage 2: freeze the weights of the last epoch of every map-session training
# (39 epochs Wild-Places, 20 DigiForests; the settings frozen in stage 1).
set -euo pipefail
cd "$(dirname "$0")/../.."
export WORK_ROOT=/home/leonard/git/ellipse-recog/data/work OMP_NUM_THREADS=1
T=/home/leonard/git/ellipse-recog/scripts/tools
PY="env -u PYTHONPATH uv run python scripts/baseline_scale/bev_forest_train.py"
for s in V-01 V-02 V-03 V-04; do $T/mem_run.sh 4 $PY freeze --name "map_$s" --run "map_$s" --epoch 39; done
for s in c1_2023-03_exp11-c1 d2_2023-03_exp20-d2 m2_2023-03_exp04-m2; do
  $T/mem_run.sh 4 $PY freeze --name "map_$s" --run "map_$s" --epoch 20
done
