#!/usr/bin/env bash
# Evaluation of a piece run with 2,048 bins per piece (agent "key"; tune; CPU): per-query CSVs at 8, 512 and 2,048
# bins, the control (flight pieces left out), the list coverage at 512 and 2,048 bins (count and tail order), the lists
# of 1,000 at 2,048 bins (count order; ORDNFA=1: also tail order).
#   bash scripts/aerial/ky_eval_bins.sh <tag> <run id>
set -uo pipefail
cd "$(dirname "$0")/../.."
export WORK_ROOT=${WORK_ROOT:-/home/leonard/git/ellipse-recog/data/work}
TAG=$1
RUN=$2
M="scripts/tools/mem_run.sh 6 env -u PYTHONPATH OMP_NUM_THREADS=1 nice -n 10 uv run python"
L=$WORK_ROOT/demos/aerial/pieces_logs/eval_$TAG.log
{
  $M scripts/aerial/pc_eval.py --tag "$TAG" --run "$RUN" --B 8 512 2048
  $M scripts/aerial/pc_eval.py --tag "$TAG" --run "$RUN" --B 8 512 2048 --drop-flight
  $M scripts/aerial/pc_eval.py --tag "$TAG" --run "$RUN" --B 2048 --nhyp 1000 --only-hyp
  $M scripts/aerial/pc_eval.py --tag "$TAG" --run "$RUN" --B 2048 --nhyp 1000 --only-hyp --drop-flight
  $M scripts/aerial/pc_lists.py "$RUN-g512-s0" "$RUN-g2048-s0"
  $M scripts/aerial/pc_order.py --tags "$TAG" --B 512 2048 --strip 0 ${ORDNFA:+--write $TAG:ordnfa:$RUN}
} >> "$L" 2>&1
grep -v Warn "$L" | grep -E "g8-s0:|g8-s0-nim:|true group among|B=512: count|B=2048: count" | tail -8
