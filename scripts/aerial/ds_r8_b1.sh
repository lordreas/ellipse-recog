#!/usr/bin/env bash
# Round 8, part B1 of the agent "desc": the single-corner vote on ALL AMvalley01 queries (625 km2), then the code
# count, the per-query rule and the two-view rule (run name r8s-AMvalley01).
set -uo pipefail
cd "$(dirname "$0")/../.."
export WORK_ROOT=${WORK_ROOT:-/home/leonard/git/ellipse-recog/data/work}
L=$WORK_ROOT/demos/aerial/desc/logs
PY="env -u PYTHONPATH OMP_NUM_THREADS=2 .venv/bin/python"
s=AMvalley01
/home/leonard/git/ellipse-recog/scripts/tools/gpu_lock.sh shared scripts/tools/mem_run.sh 10 $PY scripts/aerial/ds_r6_s.py \
  --seq $s --name r8s > "$L/r8-b1-vote.log" 2>&1
tail -n 1 "$L/r8-b1-vote.log"
P="scripts/tools/mem_run.sh 10 $PY scripts/aerial/ds_r3.py"
{ $P rescore --seq $s --run r8s-$s --code bin64 --det harris05_d30k_ow4 --map big_d_harris05_d30k_ow4_z19 --half 12500 &&
  $P decide --seq $s --run r8s-$s --rule perq --dtag=-perq && $P table --run r8s-$s --level 1e-7; } > "$L/r8-b1-chain.log" 2>&1
tail -n 1 "$L/r8-b1-chain.log"
