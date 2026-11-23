#!/usr/bin/env bash
# Package B (night 2026-11-23): every learned detector at 0.5 and 0.25 m per pixel, 5,000 per km2 (kp_learned.py).
set -uo pipefail
cd "$(dirname "$0")/../.."
PYK=/home/leonard/git/ellipse-recog/data/work/envs/kpts/.venv/bin/python
for D in ${DETS:-dedode2 dedode aliked disk xfeat}; do
  for R in ${RES:-0.5 0.25}; do
    /home/leonard/git/ellipse-recog/scripts/tools/gpu_lock.sh shared scripts/tools/mem_run.sh 8 env -u PYTHONPATH \
      OMP_NUM_THREADS=2 nice -n 10 $PYK -I scripts/aerial/kp_learned.py --det $D --res $R 2>&1 | grep -v "%" | tail -n 2
  done
done
