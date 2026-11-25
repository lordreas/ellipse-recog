#!/usr/bin/env bash
# ORACLE runs of the second geometric check (check2 started from the true pose), single images and strips of 7.
#   bash scripts/aerial/g2_oracle.sh [tk2460]
set -euo pipefail
SIZE=${1:-tk2460}
export WORK_ROOT=/home/leonard/git/ellipse-recog/data/work
M="scripts/tools/mem_run.sh 10 env -u PYTHONPATH uv run python"
OMP_NUM_THREADS=1 nice -n 10 $M scripts/aerial/g2_oracle.py --strip 0 --name "${SIZE}-t12-s0"
OMP_NUM_THREADS=1 nice -n 10 $M scripts/aerial/g2_oracle.py --strip 3 --name "${SIZE}s-t12-s3"
