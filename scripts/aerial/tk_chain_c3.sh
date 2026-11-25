#!/usr/bin/env bash
# Slot c (replaces tk_chain_c2.sh; tune only): after k3-diff12 at 2,460 km2, the second process of the scale-free
# triple at 2,460 km2 (claim files), then the evaluation after both processes.
#   bash scripts/aerial/tk_chain_c3.sh <pid of the k3-diff12 job> <pid of the first k3f 2,460 subshell>
set -uo pipefail
cd "$(dirname "$0")/../.."
export WORK_ROOT=${WORK_ROOT:-/home/leonard/git/ellipse-recog/data/work}
L=$WORK_ROOT/demos/aerial/tk_logs
tail --pid="$1" -f /dev/null
T=tk_h24800_p5o200_k3f-rel012-r0p06
SLOT=c GPU_GB=3.5 bash scripts/aerial/tk_job.sh "$T" --form k3f-rel012-r0.06 --half 24800 --overlap 200 --scale-test \
  --every 2 --claim
tail --pid="$2" -f /dev/null
D=$WORK_ROOT/demos/aerial/pieces_runs/$T/s0
for c in "$D"/*.claim; do                              # claims of pieces whose process stopped before writing them
  [ -e "$c" ] && [ ! -e "${c%.claim}.npz" ] && rm -f "$c"
done
SLOT=c GPU_GB=3.5 bash scripts/aerial/tk_job.sh "$T" --form k3f-rel012-r0.06 --half 24800 --overlap 200 --scale-test \
  --every 2 --claim                                    # a piece left by an out-of-memory stop (claims removed below)
bash scripts/aerial/tk_eval.sh "$T" tk-tune-B24.8km-P5o200-k3f-rel012-r0.06 >> "$L/eval_$T.log" 2>&1
echo "$(date +%T) run done 2460 k3f-rel012-r0.06 (two processes)" >> "$L/batch.log"
