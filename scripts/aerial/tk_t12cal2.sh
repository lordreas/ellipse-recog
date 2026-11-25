#!/usr/bin/env bash
# Controller of the calibrated t12q4k run at 2,460 km2 (replaces the end of tk_t12cal.sh; GPU total 26 GB from 03:00):
# three more processes on the shared pieces (claim files), then after all processes of the run: the claims of stopped
# pieces cleared, one resume pass, the evaluation, the image check (no scale parameter in it: run unchanged).
set -uo pipefail
cd "$(dirname "$0")/../.."
export WORK_ROOT=${WORK_ROOT:-/home/leonard/git/ellipse-recog/data/work}
L=$WORK_ROOT/demos/aerial/tk_logs
T=tk_h24800_p5o200_k3-fit-qt12-q4096-qs0p97
R=tk-tune-B24.8km-P5o200-k3-fit-qt12-q4096-qs0.97
ARGS="--form k3-fit-qt12-q4096 --half 24800 --overlap 200 --every 2 --qscale 0.97 --claim"
for s in i j k; do
  SLOT=$s GPU_GB=3.5 bash scripts/aerial/tk_job.sh "$T" $ARGS &
  sleep 20
done
while p=$(pgrep -f "tk_run.py --tag $T " | head -1); [ -n "$p" ]; do tail --pid="$p" -f /dev/null; done
wait
D=$WORK_ROOT/demos/aerial/pieces_runs/$T/s0
for c in "$D"/*.claim; do
  [ -e "$c" ] && [ ! -e "${c%.claim}.npz" ] && rm -f "$c"
done
SLOT=h GPU_GB=3.5 bash scripts/aerial/tk_job.sh "$T" $ARGS
bash scripts/aerial/tk_eval.sh "$T" "$R" >> "$L/eval_$T.log" 2>&1
echo "$(date +%T) run done 2460 t12q4k qscale 0.97" >> "$L/batch.log"
NMAX=300 NS="100 300" bash scripts/aerial/tk_ic.sh "$R" ordnfa > "$L/ic_t12cal.log" 2>&1
echo "$(date +%T) image check done t12q4k qscale 0.97" >> "$L/batch.log"
