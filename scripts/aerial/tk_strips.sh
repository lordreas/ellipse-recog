#!/usr/bin/env bash
# Strips of 7 images at 2,460 km2 (lead's follow-up of 2026-11-25 03:20; tune only, all 204 queries, 512 bins, dense
# count, controls by omission of the flight pieces):
#   (a) triples, last night's strip setting (4,096 query triples, 2 m) with the layout and bound key of the agent "key"
#       (configs/aerial/ky/c64_q4k_f10n10_kbL.toml): pc_run.py in two processes on disjoint pieces;
#   (b) pairs with 2 directions in the key (k2-rel01-key; 408 query pairs per strip median, 502 at most: no cap):
#       tk_run.py in two processes on shared pieces (claim files);
# then the lists in tail order, the rank merge (b) + (a) and the image checks (strip threshold 4.813 of the protocol).
#   bash scripts/aerial/tk_strips.sh
set -uo pipefail
cd "$(dirname "$0")/../.."
export WORK_ROOT=${WORK_ROOT:-/home/leonard/git/ellipse-recog/data/work}
L=$WORK_ROOT/demos/aerial/tk_logs
M="scripts/tools/mem_run.sh 8 env -u PYTHONPATH OMP_NUM_THREADS=2 nice -n 10 uv run python"
P=pc-hyp1000-
TA=tk_h24800_p5o200_s3q4k_kbL_b512
RA=tk-tune-B24.8km-P5o200-dircd12kq4k-kbL
TB=tk_h24800_p5o200_k2-rel01-key-s3
RB=tk-tune-B24.8km-P5o200-k2-rel01-key-s7
AARGS="--half 24800 --size 5000 --overlap 200 --B 512 --order stable --strips 3 --config configs/aerial/ky/c64_q4k_f10n10_kbL.toml
  --map-dir harris05_d5k_ow4 --qvariant d_harris05_d5k_ow4_z19 --count-variant d_harris05_d12k_ow4_z19 --piece-dirs"
BARGS="--form k2-rel01-key --half 24800 --overlap 200 --strips 3 --claim"
p1=$(seq -s, 0 49); p2=$(seq -s, 50 99)
( GPU_GB=3.5 bash scripts/aerial/tk_pcjob.sh "$TA" $AARGS --pieces "$p1" ) &
A1=$!
( GPU_GB=3.5 bash scripts/aerial/tk_pcjob.sh "$TA" $AARGS --pieces "$p2" ) &
A2=$!
( SLOT=s1 GPU_GB=3.5 bash scripts/aerial/tk_job.sh "$TB" $BARGS ) &
B1=$!
sleep 30
( SLOT=s2 GPU_GB=3.5 bash scripts/aerial/tk_job.sh "$TB" $BARGS ) &
B2=$!
# (a): when both processes end, a pass over all pieces (pieces of a stopped process), the lists, the image check
( wait $A1 $A2 2>/dev/null; tail --pid=$A1 -f /dev/null; tail --pid=$A2 -f /dev/null
  GPU_GB=3.5 bash scripts/aerial/tk_pcjob.sh "$TA" $AARGS
  STRIP=3 bash scripts/aerial/tk_eval.sh "$TA" "$RA" >> "$L/eval_$TA.log" 2>&1
  echo "$(date +%T) strips (a) evaluated" >> "$L/batch.log"
  bash scripts/aerial/tk_ic2.sh tk2460s-ref-g512-s3-ordnfa ${P}$RA-g512-s3-ordnfa.npz ${P}$RA-g512-s3-nim-ordnfa.npz \
    $RA-g512-s3.json $RA-g512-s3-nim.json > "$L/ic_tk2460s-ref.log" 2>&1
  echo "$(date +%T) image check done strips (a)" >> "$L/batch.log" ) &
CA=$!
# (b): after both processes: the claims of stopped pieces cleared, one pass, the lists; then the rank merge with (a)
tail --pid=$B1 -f /dev/null; tail --pid=$B2 -f /dev/null
D=$WORK_ROOT/demos/aerial/pieces_runs/$TB/s3
for c in "$D"/*.claim; do [ -e "$c" ] && [ ! -e "${c%.claim}.npz" ] && rm -f "$c"; done
SLOT=s1 GPU_GB=3.5 bash scripts/aerial/tk_job.sh "$TB" $BARGS
STRIP=3 bash scripts/aerial/tk_eval.sh "$TB" "$RB" >> "$L/eval_$TB.log" 2>&1
echo "$(date +%T) strips (b) evaluated" >> "$L/batch.log"
tail --pid=$CA -f /dev/null                            # the lists of (a) and the GPU: after the image check of (a)
bash scripts/aerial/tk_ic2.sh tk2460s-k2-g512-s3-ordnfa ${P}$RB-g512-s3-ordnfa.npz ${P}$RB-g512-s3-nim-ordnfa.npz \
  $RB-g512-s3.json $RB-g512-s3-nim.json > "$L/ic_tk2460s-k2.log" 2>&1
echo "$(date +%T) image check done strips (b)" >> "$L/batch.log"
MR=tk-tune-B24.8km-P5o200-s7-mergedrrk2k3
for s in "" "-nim"; do
  $M scripts/aerial/tk_merge_lists.py ${P}$RB-g512-s3$s-ordnfa.npz ${P}$RA-g512-s3$s-ordnfa.npz \
    ${P}$MR-g512-s3$s-ordnfa.npz --mode rank >> "$L/strips_merge.log" 2>&1
done
bash scripts/aerial/tk_ic2.sh tk2460s-mrrk2k3-g512-s3-ordnfa ${P}$MR-g512-s3-ordnfa.npz ${P}$MR-g512-s3-nim-ordnfa.npz \
  $RB-g512-s3.json $RB-g512-s3-nim.json > "$L/ic_tk2460s-mrrk2k3.log" 2>&1
echo "$(date +%T) image check done strips rank merge (b)+(a)" >> "$L/batch.log"
