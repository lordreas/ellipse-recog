#!/usr/bin/env bash
# Evaluation of one k-tuple run (brief "tuples"; tune part only): per-query CSVs at B = 8 (today's rule) and 512,
# lists of 1,000 in count order (pc_eval) and in tail order (pc_order), the not-in-map control: piece runs by
# omission of the flight pieces (-nim), single-map runs from the separate control run (<control tag>, -nimmap).
#   bash scripts/aerial/tk_eval.sh <tag> <run id> [<control tag> | none]
set -uo pipefail
cd "$(dirname "$0")/../.."
export WORK_ROOT=${WORK_ROOT:-/home/leonard/git/ellipse-recog/data/work}
TAG=$1
RUN=$2
CTAG=${3:-}
STRIP=${STRIP:-0}                                     # strips of 7: STRIP=3 (the lists of pc_order)
M="scripts/tools/mem_run.sh 8 env -u PYTHONPATH OMP_NUM_THREADS=2 nice -n 10 uv run python"
$M scripts/aerial/tk_eval.py --tag "$TAG" --run "$RUN" --B 8 512
$M scripts/aerial/tk_eval.py --tag "$TAG" --run "$RUN" --B 512 --nhyp 1000 --only-hyp
if [ "$CTAG" = none ]; then                               # single map without a control run (lists, coverage only)
  $M scripts/aerial/pc_order.py --tags "$TAG" --B 512 --strip "$STRIP" --write "$TAG:ordnfa:$RUN"
elif [ -z "$CTAG" ]; then
  $M scripts/aerial/tk_eval.py --tag "$TAG" --run "$RUN" --B 8 512 --drop-flight
  $M scripts/aerial/tk_eval.py --tag "$TAG" --run "$RUN" --B 512 --nhyp 1000 --only-hyp --drop-flight
  $M scripts/aerial/pc_order.py --tags "$TAG" --B 512 --strip "$STRIP" --write "$TAG:ordnfa:$RUN"
else
  $M scripts/aerial/tk_eval.py --tag "$CTAG" --run "$RUN-nimmap" --B 8 512
  $M scripts/aerial/tk_eval.py --tag "$CTAG" --run "$RUN-nimmap" --B 512 --nhyp 1000 --only-hyp
  $M scripts/aerial/pc_order.py --tags "$TAG" --B 512 --strip "$STRIP" --write "$TAG:ordnfa:$RUN"
  $M scripts/aerial/pc_order.py --tags "$CTAG" --B 512 --strip "$STRIP" --no-eval --write "$CTAG:ordnfa:$RUN-nimmap"
fi
echo "evaluated $TAG $RUN"
