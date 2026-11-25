#!/usr/bin/env bash
# Slot c after k3-diff12 at 2,460 km2 (tune only): the image check of the pair list at 2,460 km2 (frozen protocol,
# tail order, N = 100 / 300 of 1,000), then the second process of the scale-free triple at 2,460 km2 (claim files),
# and the evaluation of that run after both processes.
#   bash scripts/aerial/tk_chain_c2.sh <pid of the k3-diff12 job> <pid of the first k3f 2,460 subshell>
set -uo pipefail
cd "$(dirname "$0")/../.."
export WORK_ROOT=${WORK_ROOT:-/home/leonard/git/ellipse-recog/data/work}
L=$WORK_ROOT/demos/aerial/tk_logs
tail --pid="$1" -f /dev/null
NMAX=1000 NS="100 300" bash scripts/aerial/tk_ic.sh tk-tune-B24.8km-P5o200-k2-rel01-key ordnfa > "$L/ic_k2_2460.log" 2>&1
echo "$(date +%T) image check done k2 2460" >> "$L/batch.log"
T=tk_h24800_p5o200_k3f-rel012-r0p06
SLOT=c GPU_GB=3.5 bash scripts/aerial/tk_job.sh "$T" --form k3f-rel012-r0.06 --half 24800 --overlap 200 --scale-test \
  --every 2 --claim
tail --pid="$2" -f /dev/null
bash scripts/aerial/tk_eval.sh "$T" tk-tune-B24.8km-P5o200-k3f-rel012-r0.06 >> "$L/eval_$T.log" 2>&1
echo "$(date +%T) run done 2460 k3f-rel012-r0.06 (two processes)" >> "$L/batch.log"
