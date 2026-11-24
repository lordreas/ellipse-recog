#!/usr/bin/env bash
# Reruns of the two 100 km2 unknown-scale runs that stopped with CUDA out-of-memory while the card was full (23:00).
set -uo pipefail
cd "$(dirname "$0")/../.."
export WORK_ROOT=${WORK_ROOT:-/home/leonard/git/ellipse-recog/data/work}
L=$WORK_ROOT/demos/aerial/tk_logs
bash scripts/aerial/tk_job.sh tk_h5000_single_nim_k3f-rel012-r0p06 --form k3f-rel012-r0.06 --half 5000 --single \
  --exclude-flight --scale-test
bash scripts/aerial/tk_eval.sh tk_h5000_single_k3f-rel012-r0p06 tk-tune-B5km-single-k3f-rel012-r0.06 \
  tk_h5000_single_nim_k3f-rel012-r0p06 >> "$L/eval_tk_h5000_single_k3f-rel012-r0p06.log" 2>&1 &
bash scripts/aerial/tk_job.sh tk_h5000_single_k4f-rel0123-r0p06 --form k4f-rel0123-r0.06 --half 5000 --single --scale-test
bash scripts/aerial/tk_eval.sh tk_h5000_single_k4f-rel0123-r0p06 tk-tune-B5km-single-k4f-rel0123-r0.06 \
  tk_h5000_single_nim_k4f-rel0123-r0p06 >> "$L/eval_tk_h5000_single_k4f-rel0123-r0p06.log" 2>&1 &
wait
echo "$(date +%T) rerun scale100 done" >> "$L/batch.log"
