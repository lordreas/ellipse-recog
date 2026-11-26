#!/usr/bin/env bash
# Accumulated query form on MCD (ORACLE odometry): keyframes, objects and our reference for N sweeps.
#   bash scripts/commerge/cm_acc.sh <query session> <N> [<map session>]
set -euo pipefail
cd "$(dirname "$0")/../.."
q=$1; n=$2; m=${3:-ntu_day_01}
scripts/tools/mem_run.sh 8 env -u PYTHONPATH uv run --no-sync python scripts/commerge/mcd_prep.py --seq "$q" --accumulate "$n"
scripts/tools/mem_run.sh 8 env -u PYTHONPATH uv run --no-sync python scripts/commerge/mcd_run.py objects --seq "${q}_acc${n}"
scripts/tools/mem_run.sh 8 env -u PYTHONPATH uv run --no-sync python scripts/commerge/mcd_run.py solid --seq "${q}_acc${n}"
bash scripts/commerge/cm_ours.sh "$m" "${q}_acc${n}" 2>&1 | tail -1
