#!/usr/bin/env bash
# The scale-free triple at 2,460 km2 (unknown flight height, every second query; tune only) in two processes that
# share the pieces (claim files): the first in slot b after the 625 km2 batch, the second in slot c after the k3-diff12
# run; the evaluation after both.   bash scripts/aerial/tk_k3f2460.sh <pid of the 625 km2 k3f batch> <pid of k3-diff12>
set -uo pipefail
cd "$(dirname "$0")/../.."
export WORK_ROOT=${WORK_ROOT:-/home/leonard/git/ellipse-recog/data/work}
L=$WORK_ROOT/demos/aerial/tk_logs
T=tk_h24800_p5o200_k3f-rel012-r0p06
R=tk-tune-B24.8km-P5o200-k3f-rel012-r0.06
ARGS="--form k3f-rel012-r0.06 --half 24800 --overlap 200 --scale-test --every 2 --claim"
( tail --pid="$1" -f /dev/null; SLOT=b GPU_GB=3.5 bash scripts/aerial/tk_job.sh "$T" $ARGS ) &
( tail --pid="$2" -f /dev/null; sleep 30; SLOT=c GPU_GB=3.5 bash scripts/aerial/tk_job.sh "${T}" $ARGS ) &
wait
bash scripts/aerial/tk_eval.sh "$T" "$R" >> "$L/eval_$T.log" 2>&1
echo "$(date +%T) run done 2460 k3f-rel012-r0.06 (two processes)" >> "$L/batch.log"
