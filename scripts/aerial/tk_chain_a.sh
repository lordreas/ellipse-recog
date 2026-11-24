#!/usr/bin/env bash
# Slot-a chain after the lead's messages of 2026-11-24 23:00-23:10 (tune only, 100 km2 single map): the 4-point form
# with 4 directions without the query cap (the cap of 1,024 largest-span tuples removes most tuples the map has), the
# tolerance, the cap for the triples, then the rest of the ablation.   bash scripts/aerial/tk_chain_a.sh <pid>
set -uo pipefail
cd "$(dirname "$0")/../.."
export WORK_ROOT=${WORK_ROOT:-/home/leonard/git/ellipse-recog/data/work}
L=$WORK_ROOT/demos/aerial/tk_logs
if [ $# -ge 1 ]; then
  tail --pid="$1" -f /dev/null
  bash scripts/aerial/tk_eval.sh tk_h5000_single_k4-rel0123-r3p5 tk-tune-B5km-single-k4-rel0123-r3.5 none \
    >> "$L/eval_tk_h5000_single_k4-rel0123-r3p5.log" 2>&1 &
fi
bash scripts/aerial/tk_batch.sh 100 k4-rel0123-q99999 k4-rel0123-q99999-r3.5
bash scripts/aerial/tk_path.sh k3-fit-q99999 k4-rel0123-q99999-r3.5-t15 k4-q99999 k5-q99999
bash scripts/aerial/tk_batch.sh 100 k3-diff1 k3-diff12
bash scripts/aerial/tk_path.sh k4-fit-q99999 k4-drop4-q99999
wait
