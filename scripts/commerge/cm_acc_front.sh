#!/usr/bin/env bash
# Front part on the accumulated query form against map keyframes accumulated the same way (ORACLE odometry on both).
#   bash scripts/commerge/cm_acc_front.sh <N>
set -euo pipefail
cd "$(dirname "$0")/../.."
n=$1
scripts/tools/mem_run.sh 8 env -u PYTHONPATH uv run --no-sync python scripts/commerge/mcd_prep.py --seq ntu_day_01 --accumulate "$n"
scripts/tools/mem_run.sh 8 env -u PYTHONPATH uv run --no-sync python scripts/commerge/mcd_run.py solid --seq "ntu_day_01_acc${n}"
bash scripts/commerge/cm_c3front.sh ntu_day_01 "ntu_day_02_acc${n}" 3
bash scripts/commerge/cm_c3front.sh ntu_day_01 "ntu_day_10_acc${n}" 3
