#!/usr/bin/env bash
# One slot (e) for the two resumes after the out-of-memory stops of 00:50 (the card was full): the pairs at 2,460 km2
# (9 pieces left), then the 4-point form at 2,460 km2; each followed by its evaluation (tune only).
set -uo pipefail
cd "$(dirname "$0")/../.."
export WORK_ROOT=${WORK_ROOT:-/home/leonard/git/ellipse-recog/data/work}
L=$WORK_ROOT/demos/aerial/tk_logs
for F in k2-rel01-key k4-rel0123-q99999; do
  T=tk_h24800_p5o200_$F
  SLOT=e GPU_GB=3.5 bash scripts/aerial/tk_job.sh "$T" --form "$F" --half 24800 --overlap 200 --every 2
  bash scripts/aerial/tk_eval.sh "$T" "tk-tune-B24.8km-P5o200-$F" >> "$L/eval_$T.log" 2>&1 &
  echo "$(date +%T) run done 2460 $F (resume e)" >> "$L/batch.log"
done
wait
