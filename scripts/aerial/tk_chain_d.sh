#!/usr/bin/env bash
# Chains after the pairs' 625 km2 result (2026-11-24 23:35; tune only, GPU total 12 GB): slot d the pairs and the
# triples with 1 direction difference at 2,460 km2 (every second query); the evaluation of the running k3-diff12 job at
# 2,460 km2 (slot c, after it ends); slot b the scale-free triple at 2,460 km2 after its 625 km2 batch.
#   bash scripts/aerial/tk_chain_d.sh <pid of the k3-diff12 job> <pid of the 625 km2 k3f batch>
set -uo pipefail
cd "$(dirname "$0")/../.."
export WORK_ROOT=${WORK_ROOT:-/home/leonard/git/ellipse-recog/data/work}
L=$WORK_ROOT/demos/aerial/tk_logs
( tail --pid="$1" -f /dev/null
  bash scripts/aerial/tk_eval.sh tk_h24800_p5o200_k3-diff12 tk-tune-B24.8km-P5o200-k3-diff12 \
    >> "$L/eval_tk_h24800_p5o200_k3-diff12.log" 2>&1 ) &
( tail --pid="$2" -f /dev/null
  SLOT=b GPU_GB=3.5 EXTRA="--scale-test --every 2" bash scripts/aerial/tk_batch.sh 2460 k3f-rel012-r0.06 ) &
SLOT=d GPU_GB=3.5 EXTRA="--every 2" bash scripts/aerial/tk_batch.sh 2460 k2-rel01-key k3-diff1
wait
