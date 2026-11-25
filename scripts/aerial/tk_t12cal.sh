#!/usr/bin/env bash
# The best single form with the scale calibration at 2,460 km2 (lead's step 3 of 02:40; tune only): triples with 12
# query neighbours and 4,096 query triples (map take 8, 2.5 m, the 3-direction test: the t12q4k setting of the agent
# "key", here with the test after the lookup), query scale x 0.97; every 2nd tune query (102), two processes sharing
# the pieces (claim files): the first after <pid1>, the second after <pid2> and <pid3>; then the evaluation (lists in
# tail order, control by omission) and the image check (it warps the drone image with the measured height: no scale
# parameter, run unchanged).   bash scripts/aerial/tk_t12cal.sh <pid1> <pid2> <pid3>
set -uo pipefail
cd "$(dirname "$0")/../.."
export WORK_ROOT=${WORK_ROOT:-/home/leonard/git/ellipse-recog/data/work}
L=$WORK_ROOT/demos/aerial/tk_logs
T=tk_h24800_p5o200_k3-fit-qt12-q4096-qs0p97
R=tk-tune-B24.8km-P5o200-k3-fit-qt12-q4096-qs0.97
ARGS="--form k3-fit-qt12-q4096 --half 24800 --overlap 200 --every 2 --qscale 0.97 --claim"
( tail --pid="$1" -f /dev/null; SLOT=h GPU_GB=3.5 bash scripts/aerial/tk_job.sh "$T" $ARGS ) &
( tail --pid="$2" -f /dev/null; tail --pid="$3" -f /dev/null; SLOT=i GPU_GB=3.5 bash scripts/aerial/tk_job.sh "$T" $ARGS ) &
wait
D=$WORK_ROOT/demos/aerial/pieces_runs/$T/s0
for c in "$D"/*.claim; do                              # claims of pieces whose process stopped before writing them
  [ -e "$c" ] && [ ! -e "${c%.claim}.npz" ] && rm -f "$c"
done
SLOT=h GPU_GB=3.5 bash scripts/aerial/tk_job.sh "$T" $ARGS
bash scripts/aerial/tk_eval.sh "$T" "$R" >> "$L/eval_$T.log" 2>&1
echo "$(date +%T) run done 2460 t12q4k qscale 0.97" >> "$L/batch.log"
NMAX=300 NS="100 300" bash scripts/aerial/tk_ic.sh "$R" ordnfa > "$L/ic_t12cal.log" 2>&1
echo "$(date +%T) image check done t12q4k qscale 0.97" >> "$L/batch.log"
