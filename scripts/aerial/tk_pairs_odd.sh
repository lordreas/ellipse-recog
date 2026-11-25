#!/usr/bin/env bash
# The pairs at 2,460 km2 on the other 102 tune queries (offset 1, every 2; lead's priority 1 of 01:15; tune only).
set -uo pipefail
cd "$(dirname "$0")/../.."
export WORK_ROOT=${WORK_ROOT:-/home/leonard/git/ellipse-recog/data/work}
L=$WORK_ROOT/demos/aerial/tk_logs
T=tk_h24800_p5o200_k2-rel01-key-odd
SLOT=d GPU_GB=3.5 bash scripts/aerial/tk_job.sh "$T" --form k2-rel01-key --half 24800 --overlap 200 --every 2 --offset 1
SLOT=d GPU_GB=3.5 bash scripts/aerial/tk_job.sh "$T" --form k2-rel01-key --half 24800 --overlap 200 --every 2 --offset 1
echo "$(date +%T) run done 2460 k2-rel01-key odd" >> "$L/batch.log"
