#!/usr/bin/env bash
# Rows (b) and (e) of the 2,460 km2 comparison table (lead's request of 2026-11-25 01:30; tune only): the merged list
# of the pairs (all 204 queries) and the t12q4k triples of the agent "key" (tail order, my alias of its pc_order
# lists: tk-ky2460-t12q4k), with the control; then the image checks of the t12q4k list and of the merged list, after
# the process given (the image checks of tk_chain_d2.sh; GPU memory).   bash scripts/aerial/tk_ic2460be.sh <pid>
set -uo pipefail
cd "$(dirname "$0")/../.."
export WORK_ROOT=${WORK_ROOT:-/home/leonard/git/ellipse-recog/data/work}
L=$WORK_ROOT/demos/aerial/tk_logs
M="scripts/tools/mem_run.sh 8 env -u PYTHONPATH OMP_NUM_THREADS=2 nice -n 10 uv run python"
P=pc-hyp1000-
K2=tk-tune-B24.8km-P5o200-k2-rel01-key-all-g512-s0
KY=ky-tune-B24.8km-P5o200-dircd12k-h25-kbL-t12q4k-g512-s0
MR=tk-tune-B24.8km-P5o200-mergedk2t12-g512-s0
$M scripts/aerial/tk_merge_lists.py ${P}$K2-ordnfa.npz ${P}tk-ky2460-t12q4k-g512-s0-ordnfa.npz ${P}$MR-ordnfa.npz \
  >> "$L/be.log" 2>&1
$M scripts/aerial/tk_merge_lists.py ${P}$K2-nim-ordnfa.npz ${P}tk-ky2460-t12q4k-g512-s0-nim-ordnfa.npz \
  ${P}$MR-nim-ordnfa.npz >> "$L/be.log" 2>&1
tail --pid="$1" -f /dev/null
bash scripts/aerial/tk_ic2.sh tk2460-t12-g512-s0-ordnfa ${P}tk-ky2460-t12q4k-g512-s0-ordnfa.npz \
  ${P}tk-ky2460-t12q4k-g512-s0-nim-ordnfa.npz $KY.json $KY-nim.json > "$L/ic_tk2460-t12.log" 2>&1
echo "$(date +%T) image check done tk2460-t12" >> "$L/batch.log"
bash scripts/aerial/tk_ic2.sh tk2460-mk2t12-g512-s0-ordnfa ${P}$MR-ordnfa.npz ${P}$MR-nim-ordnfa.npz $K2.json \
  $K2-nim.json > "$L/ic_tk2460-mk2t12.log" 2>&1
echo "$(date +%T) image check done tk2460-mk2t12" >> "$L/batch.log"
