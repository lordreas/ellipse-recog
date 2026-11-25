#!/usr/bin/env bash
# Size check of the second geometric check at 625 km2 (tune, single images; the t12 list and its control): the map
# corners of the 24800 cache inside the +-12500 m box only.
#   bash scripts/aerial/g2_625.sh
set -euo pipefail
export WORK_ROOT=/home/leonard/git/ellipse-recog/data/work
M="scripts/tools/mem_run.sh 10 env -u PYTHONPATH uv run python"
for c in "" "-nim"; do
  OMP_NUM_THREADS=1 nice -n 10 $M scripts/aerial/g2_check.py --list "pc-hyp1000-pc-tk625-t12-g512-s0${c}-ordnfa" \
    --strip 0 --N 300 --name "tk625-t12-s0${c}-rts" --workers 5 --half 12500 2>&1 | grep -v '^query '
done
