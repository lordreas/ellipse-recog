#!/usr/bin/env bash
# The rank-alternating merges at 2,460 km2 (a check next to the lead's tail-score rule; tune only): the controls, then
# the image checks of both lists after the process given (tk_ic2460be.sh; GPU memory).
#   bash scripts/aerial/tk_ic2460rr.sh <pid>
set -uo pipefail
cd "$(dirname "$0")/../.."
export WORK_ROOT=${WORK_ROOT:-/home/leonard/git/ellipse-recog/data/work}
L=$WORK_ROOT/demos/aerial/tk_logs
M="scripts/tools/mem_run.sh 8 env -u PYTHONPATH OMP_NUM_THREADS=2 nice -n 10 uv run python"
P=pc-hyp1000-
K2=tk-tune-B24.8km-P5o200-k2-rel01-key-all-g512-s0
REF=pc-tune-B24.8km-P5o200-dircd12k-h25-g512-s0
T12=tk-ky2460-t12q4k-g512-s0
for B in "k2k3 $REF" "k2t12 $T12"; do
  set -- $B
  $M scripts/aerial/tk_merge_lists.py ${P}$K2-nim-ordnfa.npz ${P}$2-nim-ordnfa.npz \
    ${P}tk-tune-B24.8km-P5o200-mergedrr$1-g512-s0-nim-ordnfa.npz --mode rank >> "$L/rr.log" 2>&1
done
tail --pid="$WAITPID" -f /dev/null
for x in k2k3 k2t12; do
  bash scripts/aerial/tk_ic2.sh tk2460-mrr$x-g512-s0-ordnfa ${P}tk-tune-B24.8km-P5o200-mergedrr$x-g512-s0-ordnfa.npz \
    ${P}tk-tune-B24.8km-P5o200-mergedrr$x-g512-s0-nim-ordnfa.npz $K2.json $K2-nim.json > "$L/ic_tk2460-mrr$x.log" 2>&1
  echo "$(date +%T) image check done tk2460-mrr$x" >> "$L/batch.log"
done
