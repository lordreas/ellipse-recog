#!/usr/bin/env bash
# Descriptor count of the merged lists and the decision without images (agent "desc", docs/sat_desc.md), TUNE part.
#   bash scripts/aerial/ds_rs_runs.sh <list> <keep> <tag>      e.g. sc-r1-hyp-b512-P4 16 ds-rs-P4-k16
# The list and its control (-nim) are re-scored (ds_rescore.py), re-ordered by the descriptor tail and decided
# (ds_decide.py -> ni_decide.py; thresholds from all tune queries and from halves).
set -uo pipefail
cd "$(dirname "$0")/../.."
export WORK_ROOT=${WORK_ROOT:-/home/leonard/git/ellipse-recog/data/work}
PY="env -u PYTHONPATH OMP_NUM_THREADS=2 .venv/bin/python"
L=$1; K=$2; TAG=$3
case "$L" in
  *-ordnfa) NIM="${L%-ordnfa}-nim-ordnfa" ;;
  *) NIM="$L-nim" ;;
esac
scripts/tools/mem_run.sh 8 $PY scripts/aerial/ds_rescore.py --list "$L" --keep "$K" | tail -n 5
scripts/tools/mem_run.sh 8 $PY scripts/aerial/ds_rescore.py --list "$NIM" --keep "$K" | tail -n 1
scripts/tools/mem_run.sh 6 $PY scripts/aerial/ds_decide.py --list "$L" --keep "$K" --tag "$TAG" --halves | grep -v "^wrote"
