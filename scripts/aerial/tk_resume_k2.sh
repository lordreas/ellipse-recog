#!/usr/bin/env bash
# Resume of the pairs at 2,460 km2 after the out-of-memory stop at 00:50 (card full; 91 pieces done), then the
# evaluation (tune only).
set -uo pipefail
cd "$(dirname "$0")/../.."
export WORK_ROOT=${WORK_ROOT:-/home/leonard/git/ellipse-recog/data/work}
L=$WORK_ROOT/demos/aerial/tk_logs
T=tk_h24800_p5o200_k2-rel01-key
SLOT=e GPU_GB=3.5 bash scripts/aerial/tk_job.sh "$T" --form k2-rel01-key --half 24800 --overlap 200 --every 2
bash scripts/aerial/tk_eval.sh "$T" tk-tune-B24.8km-P5o200-k2-rel01-key >> "$L/eval_$T.log" 2>&1
echo "$(date +%T) run done 2460 k2-rel01-key (resumed)" >> "$L/batch.log"
