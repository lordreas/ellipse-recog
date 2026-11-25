#!/usr/bin/env bash
# Second resume of the 4-point form at 2,460 km2 (it stopped at its 3.5 GB cap while building a dense piece; 41 pieces
# done): cap 4.5 GB, then the evaluation (tune only).
set -uo pipefail
cd "$(dirname "$0")/../.."
export WORK_ROOT=${WORK_ROOT:-/home/leonard/git/ellipse-recog/data/work}
L=$WORK_ROOT/demos/aerial/tk_logs
T=tk_h24800_p5o200_k4-rel0123-q99999
for i in 1 2; do
  SLOT=e GPU_GB=5.5 bash scripts/aerial/tk_job.sh "$T" --form k4-rel0123-q99999 --half 24800 --overlap 200 --every 2
done
bash scripts/aerial/tk_eval.sh "$T" tk-tune-B24.8km-P5o200-k4-rel0123-q99999 >> "$L/eval_$T.log" 2>&1
echo "$(date +%T) run done 2460 k4-rel0123-q99999 (resume c)" >> "$L/batch.log"
