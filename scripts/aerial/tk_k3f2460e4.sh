#!/usr/bin/env bash
# The scale-free triple at 2,460 km2 with the unknown flight height, every 4th tune query (51; lead's order of 02:40),
# control by omission in the same run; then the evaluation (tune only).
set -uo pipefail
cd "$(dirname "$0")/../.."
export WORK_ROOT=${WORK_ROOT:-/home/leonard/git/ellipse-recog/data/work}
L=$WORK_ROOT/demos/aerial/tk_logs
T=tk_h24800_p5o200_k3f-rel012-r0p06-e4
for i in 1 2; do
  SLOT=g GPU_GB=3.5 bash scripts/aerial/tk_job.sh "$T" --form k3f-rel012-r0.06 --half 24800 --overlap 200 --scale-test --every 4
done
bash scripts/aerial/tk_eval.sh "$T" tk-tune-B24.8km-P5o200-k3f-rel012-r0.06-e4 >> "$L/eval_$T.log" 2>&1
echo "$(date +%T) run done 2460 k3f every 4" >> "$L/batch.log"
