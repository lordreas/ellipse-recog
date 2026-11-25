#!/usr/bin/env bash
# Slot d after the second pair half at 2,460 km2 (lead's points 1 to 3 of 01:15; tune only): join the two halves into
# one 204-query run, evaluate it, merge the pair and triple lists (tail order) at 2,460 km2 and the controls, then the
# image check (frozen protocol, N = 100 / 300 of 1,000) of the pair list and of the merged list.
#   bash scripts/aerial/tk_chain_d2.sh <pid of tk_pairs_odd.sh>
set -uo pipefail
cd "$(dirname "$0")/../.."
export WORK_ROOT=${WORK_ROOT:-/home/leonard/git/ellipse-recog/data/work}
L=$WORK_ROOT/demos/aerial/tk_logs
RES=$WORK_ROOT/demos/aerial/results
M="scripts/tools/mem_run.sh 8 env -u PYTHONPATH OMP_NUM_THREADS=2 nice -n 10 uv run python"
tail --pid="$1" -f /dev/null
T=tk_h24800_p5o200_k2-rel01-key-all
R=tk-tune-B24.8km-P5o200-k2-rel01-key-all
$M scripts/aerial/tk_merge_halves.py tk_h24800_p5o200_k2-rel01-key tk_h24800_p5o200_k2-rel01-key-odd "$T" >> "$L/d2.log" 2>&1
bash scripts/aerial/tk_eval.sh "$T" "$R" >> "$L/eval_$T.log" 2>&1
REF=pc-hyp1000-pc-tune-B24.8km-P5o200-dircd12k-h25-g512-s0
MR=tk-tune-B24.8km-P5o200-mergedk2k3
$M scripts/aerial/tk_merge_lists.py "$RES/pc-hyp1000-$R-g512-s0-ordnfa.npz" "$RES/$REF-ordnfa.npz" \
  "$RES/pc-hyp1000-$MR-g512-s0-ordnfa.npz" >> "$L/d2.log" 2>&1
$M scripts/aerial/tk_merge_lists.py "$RES/pc-hyp1000-$R-g512-s0-nim-ordnfa.npz" "$RES/$REF-nim-ordnfa.npz" \
  "$RES/pc-hyp1000-$MR-g512-s0-nim-ordnfa.npz" >> "$L/d2.log" 2>&1
ln -sf "$RES/$R-g512-s0.json" "$RES/$MR-g512-s0.json"            # the merged lists use the queries of the pair run
ln -sf "$RES/$R-g512-s0-nim.json" "$RES/$MR-g512-s0-nim.json"
echo "$(date +%T) joined and merged 2460" >> "$L/batch.log"
tail --pid="$2" -f /dev/null                          # the image checks after those of 625 km2 (GPU memory)
NMAX=1000 NS="100 300" bash scripts/aerial/tk_ic.sh "$R" ordnfa > "$L/ic_k2_2460_all.log" 2>&1
echo "$(date +%T) image check done pairs 2460" >> "$L/batch.log"
NMAX=1000 NS="100 300" bash scripts/aerial/tk_ic.sh "$MR" ordnfa > "$L/ic_merged_2460.log" 2>&1
echo "$(date +%T) image check done merged 2460" >> "$L/batch.log"
