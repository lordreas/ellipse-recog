#!/usr/bin/env bash
# (b) of the strip runs at 2,460 km2, restarted after the fix of the backend attribute (tune only): pairs with 2
# directions in the key, three processes on shared pieces (claim files), one pass for stopped pieces, the lists; then,
# after the image check of (a) (process given), the image check of (b), the rank merge (b) + (a) and its image check.
#   bash scripts/aerial/tk_strips_b.sh <pid of the (a) chain>
set -uo pipefail
cd "$(dirname "$0")/../.."
export WORK_ROOT=${WORK_ROOT:-/home/leonard/git/ellipse-recog/data/work}
L=$WORK_ROOT/demos/aerial/tk_logs
M="scripts/tools/mem_run.sh 8 env -u PYTHONPATH OMP_NUM_THREADS=2 nice -n 10 uv run python"
P=pc-hyp1000-
RA=tk-tune-B24.8km-P5o200-dircd12kq4k-kbL
TB=tk_h24800_p5o200_k2-rel01-key-s3
RB=tk-tune-B24.8km-P5o200-k2-rel01-key-s7
BARGS="--form k2-rel01-key --half 24800 --overlap 200 --strips 3 --claim"
pids=()
for s in s1 s2 s3; do
  ( SLOT=$s GPU_GB=3.5 bash scripts/aerial/tk_job.sh "$TB" $BARGS ) &
  pids+=($!)
  sleep 30
done
for p in "${pids[@]}"; do tail --pid="$p" -f /dev/null; done
D=$WORK_ROOT/demos/aerial/pieces_runs/$TB/s3
for c in "$D"/*.claim; do [ -e "$c" ] && [ ! -e "${c%.claim}.npz" ] && rm -f "$c"; done
SLOT=s1 GPU_GB=3.5 bash scripts/aerial/tk_job.sh "$TB" $BARGS
STRIP=3 bash scripts/aerial/tk_eval.sh "$TB" "$RB" >> "$L/eval_$TB.log" 2>&1
echo "$(date +%T) strips (b) evaluated" >> "$L/batch.log"
tail --pid="$1" -f /dev/null
bash scripts/aerial/tk_ic2.sh tk2460s-k2-g512-s3-ordnfa ${P}$RB-g512-s3-ordnfa.npz ${P}$RB-g512-s3-nim-ordnfa.npz \
  $RB-g512-s3.json $RB-g512-s3-nim.json > "$L/ic_tk2460s-k2.log" 2>&1 &
MR=tk-tune-B24.8km-P5o200-s7-mergedrrk2k3
for s in "" "-nim"; do
  $M scripts/aerial/tk_merge_lists.py ${P}$RB-g512-s3$s-ordnfa.npz ${P}$RA-g512-s3$s-ordnfa.npz \
    ${P}$MR-g512-s3$s-ordnfa.npz --mode rank >> "$L/strips_merge.log" 2>&1
done
bash scripts/aerial/tk_ic2.sh tk2460s-mrrk2k3-g512-s3-ordnfa ${P}$MR-g512-s3-ordnfa.npz ${P}$MR-g512-s3-nim-ordnfa.npz \
  $RB-g512-s3.json $RB-g512-s3-nim.json > "$L/ic_tk2460s-mrrk2k3.log" 2>&1
wait
echo "$(date +%T) image checks done strips (b) and (b)+(a)" >> "$L/batch.log"
