#!/usr/bin/env bash
# Slot-a chain after the lead's message of 2026-11-24 23:35 (tune only): the 5-point form once at 100 km2, the triples
# with 1 and 2 direction differences at 100 km2 (with control), then the 4-point form with 4 directions without the
# query cap at 2,460 km2 (every second query).   bash scripts/aerial/tk_chain_a2.sh <pid of the running path job>
set -uo pipefail
cd "$(dirname "$0")/../.."
export WORK_ROOT=${WORK_ROOT:-/home/leonard/git/ellipse-recog/data/work}
L=$WORK_ROOT/demos/aerial/tk_logs
if [ $# -ge 1 ]; then
  tail --pid="$1" -f /dev/null
  bash scripts/aerial/tk_eval.sh tk_h5000_single_k4-rel0123-q99999-r3p5-t15 tk-tune-B5km-single-k4-rel0123-q99999-r3.5-t15 \
    none >> "$L/eval_tk_h5000_single_k4-rel0123-q99999-r3p5-t15.log" 2>&1 &
fi
SLOT=a bash scripts/aerial/tk_path.sh k5-q99999
SLOT=a bash scripts/aerial/tk_batch.sh 100 k3-diff1 k3-diff12
SLOT=a GPU_GB=3.5 EXTRA="--every 2" bash scripts/aerial/tk_batch.sh 2460 k4-rel0123-q99999
wait
