#!/usr/bin/env bash
# Full C2 pass (docs/lidar_commerge.md): every 2nd scan of both freeway query drives, all 615 scans of the guard set,
# then the ORACLE diagnosis on every 10th opposite-direction scan. Three processes per pack (KISS-Matcher uses about
# 4 threads each). Resumable: rerun the same command.
#   bash scripts/commerge/cm_full.sh
set -uo pipefail
cd "$(dirname "$0")/../.."
bash scripts/commerge/cm_run.sh fw-gse 3
bash scripts/commerge/cm_run.sh fw-same 3 --every 2
bash scripts/commerge/cm_run.sh fw-opp 3 --every 2
export BOREAS_ROOT=${BOREAS_ROOT:-/home/leonard/git/ellipse-recog/data/boreas}
LOGS=/home/leonard/git/ellipse-recog/data/work/demos/commerge/logs
for k in 0 1 2; do
  scripts/tools/mem_run.sh 6 env -u PYTHONPATH uv run --no-sync python scripts/commerge/cm_oracle.py \
    --pack fw-opp --every 10 --part $k/3 > "$LOGS/oracle_fw-opp_$k.log" 2>&1 &
done
wait
echo "C2 full pass finished"
