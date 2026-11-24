#!/usr/bin/env bash
# M2 of the hash levels (brief "levels"): level-2 triples (compact3 objects, 8 neighbours, key_z 1) on the map in pieces
# at 625 km2 (25 pieces of 5 km) and 2,460 km2 (100 pieces, 200 m overlap), tune, single images, 512 bins per piece;
# the per-query files (normal and the control with the flight pieces left out), and level 2 first with the level-1
# fallback combined with the level-1 runs of the pieces work (same queries, same pieces).
#   bash scripts/aerial/lv_m2.sh 625|2460
set -uo pipefail
cd "$(dirname "$0")/../.."
export WORK_ROOT=${WORK_ROOT:-/home/leonard/git/ellipse-recog/data/work}
LOCK=/home/leonard/git/ellipse-recog/scripts/tools/gpu_lock.sh
L=$WORK_ROOT/demos/aerial/pieces_logs
PY="env -u PYTHONPATH OMP_NUM_THREADS=1 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True nice -n 10 uv run python"
M="scripts/tools/mem_run.sh 10 $PY"
O="--rule compact3 --take2 8 --key-z 1 --gpu-gb 2.5"
if [ "$1" = 625 ]; then
  T=lv_h12500_c3t8z; R=lv-tune-B12.5km-P5-c3t8z; L1=pc-tune-B12.5km-P5-dircd12k-h25; A="--half 12500 --size 5000"
else
  T=lv_h24800_o200_c3t8z; R=lv-tune-B24.8km-P5o200-c3t8z; L1=pc-tune-B24.8km-P5o200-dircd12k-h25
  A="--half 24800 --size 5000 --overlap 200"
fi
$M scripts/aerial/lv_run.py --tag $T $A $O --build-only >> "$L/$T.log" 2>&1
$LOCK shared scripts/tools/mem_run.sh 10 $PY scripts/aerial/lv_run.py --tag $T $A $O >> "$L/$T.log" 2>&1 || echo "FAILED $T"
$M scripts/aerial/lv_eval.py --tag $T --run $R --nhyp 100 1000
$M scripts/aerial/lv_eval.py --tag $T --run $R --drop-flight
for B in 8 512; do
  $M scripts/aerial/lv_fallback.py --l2 $R-g512-s0 --l1 $L1-g$B-s0 --out $R-fb$B-s0 \
    --hyp2 pc-hyp1000-$R-g512-s0.npz --hyp1 pc-hyp1000-$L1-g512-s0.npz
done
