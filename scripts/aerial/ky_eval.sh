#!/usr/bin/env bash
# Evaluation of one piece run of the agent "key" (tune part only; CPU): per-query CSVs at 8 and 512 bins per piece,
# the not-in-map control (the pieces of the flight area left out), the hypothesis lists of 1,000 (map and control),
# the ORACLE list coverage in count order (pc_lists) and in count and tail order (pc_order).
#   bash scripts/aerial/ky_eval.sh <tag> <run-id>      e.g. ky_h12500_p5_dircd12k_h25_kbL_b512 ky-tune-B12.5km-P5-dircd12k-h25-kbL
set -uo pipefail
cd "$(dirname "$0")/../.."
export WORK_ROOT=${WORK_ROOT:-/home/leonard/git/ellipse-recog/data/work}
TAG=$1
RUN=$2
M="scripts/tools/mem_run.sh 6 env -u PYTHONPATH OMP_NUM_THREADS=3 nice -n 10 uv run python"
L=$WORK_ROOT/demos/aerial/pieces_logs/eval_$TAG.log
{
  $M scripts/aerial/pc_eval.py --tag "$TAG" --run "$RUN" --B 8 512
  $M scripts/aerial/pc_eval.py --tag "$TAG" --run "$RUN" --B 8 512 --drop-flight
  $M scripts/aerial/pc_eval.py --tag "$TAG" --run "$RUN" --B 512 --nhyp 1000 --only-hyp
  $M scripts/aerial/pc_eval.py --tag "$TAG" --run "$RUN" --B 512 --nhyp 1000 --only-hyp --drop-flight
  for f in $WORK_ROOT/demos/aerial/results/$RUN-g512-s[03].csv; do
    $M scripts/aerial/pc_lists.py "$(basename "$f" .csv)"
  done
  # ORDNFA=1: also the lists of 1,000 in the tail order, map and control (results/pc-hyp1000-<run>-g512-s<st>[-nim]-ordnfa.npz)
  $M scripts/aerial/pc_order.py --tags "$TAG" --B 512 --strip "$(ls $WORK_ROOT/demos/aerial/pieces_runs/$TAG | grep -o '[03]' | head -1)" \
    ${ORDNFA:+--write $TAG:ordnfa:$RUN}
} >> "$L" 2>&1
grep -E "found|true group among|B=512: count" "$L" | grep -v Warn | tail -8
