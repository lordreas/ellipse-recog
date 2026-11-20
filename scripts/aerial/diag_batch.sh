#!/usr/bin/env bash
# Found-again share, chance level and pose-search bound of the building-map candidates on the TUNE part.
set -euo pipefail
cd "$(dirname "$0")/../.."
export WORK_ROOT=${WORK_ROOT:-/home/leonard/git/ellipse-recog/data/work}
PY="env -u PYTHONPATH OMP_NUM_THREADS=3 nice -n 10 uv run python"
MEM="scripts/tools/mem_run.sh"
PART=${PART:-tune}
for R in 3 5; do
  $MEM 6 $PY scripts/aerial/diag.py --map msb --part $PART --every 1 --radius $R --half 500 --bound \
      --variants seg_roof30 seg_roof60 seg_big seg_roof
  $MEM 6 $PY scripts/aerial/diag.py --map msbc --part $PART --every 1 --radius $R --half 500 --bound --variants cor_roof30
  $MEM 6 $PY scripts/aerial/diag.py --map msb --part $PART --every 1 --radius $R --half 500 --bound --strip 3 \
      --variants seg_roof30 seg_big
done
