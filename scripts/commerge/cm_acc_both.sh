#!/usr/bin/env bash
# Tune-pair test of the accumulated form on both sides (map and query keyframes of N sweeps, ORACLE odometry) for our
# reference. Raw rows: raw/mcd-ours-ntu_day_01_acc<N>-ntu_day_02_acc<N>.
#   bash scripts/commerge/cm_acc_both.sh <N>
set -euo pipefail
cd "$(dirname "$0")/../.."
n=$1
[ -f "/home/leonard/git/ellipse-recog/data/work/demos/commerge/mcd/ntu_day_01_acc${n}/keyframes.npz" ] || \
  scripts/tools/mem_run.sh 8 env -u PYTHONPATH uv run --no-sync python scripts/commerge/mcd_prep.py --seq ntu_day_01 --accumulate "$n"
scripts/tools/mem_run.sh 8 env -u PYTHONPATH uv run --no-sync python scripts/commerge/mcd_run.py objects --seq "ntu_day_01_acc${n}"
scripts/tools/mem_run.sh 8 env -u PYTHONPATH uv run --no-sync python scripts/commerge/mcd_run.py map --seq "ntu_day_01_acc${n}"
bash scripts/commerge/cm_ours.sh "ntu_day_01_acc${n}" "ntu_day_02_acc${n}" 2>&1 | tail -1
