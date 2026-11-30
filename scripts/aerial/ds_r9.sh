#!/usr/bin/env bash
# Round 9 of the agent "desc" (docs/sat_desc.md section 17): the frozen single-corner vote on the other development
# flights, then the code count, the per-query rule, the two-view rule and the per-query table (run r9s-<seq>).
#   bash scripts/aerial/ds_r9.sh <seq> [...]
set -uo pipefail
cd "$(dirname "$0")/../.."
export WORK_ROOT=${WORK_ROOT:-/home/leonard/git/ellipse-recog/data/work}
L=$WORK_ROOT/demos/aerial/desc/logs
LOCK=/home/leonard/git/ellipse-recog/scripts/tools/gpu_lock.sh
PY="env -u PYTHONPATH OMP_NUM_THREADS=2 .venv/bin/python"
DET=harris05_d30k_ow4; MAP=big_d_${DET}_z19
for s in "$@"; do
  case $s in
    HKisland01|HKisland_GNSS01) A="--area hkisland --half 11000"; Q=$DET; G=ds-r4-$s ;;
    VPAIR-even) A="--area vpair"; Q=${DET}_c2144; G=ds-r4-$s ;;
    *) A="--area amtown --half 12500"; Q=$DET; G=ds-r3-$s-30k-h12500 ;;
  esac
  $LOCK shared scripts/tools/mem_run.sh 10 $PY scripts/aerial/ds_r9_s.py --seq $s $A --qdet $Q --grid-tag $G \
    > "$L/r9-vote-$s.log" 2>&1
  tail -n 1 "$L/r9-vote-$s.log"
  P="scripts/tools/mem_run.sh 10 $PY scripts/aerial/ds_r3.py"
  { $P rescore --seq $s --run r9s-$s --code bin64 --det $DET --qdet $Q --map $MAP $A &&
    $P decide --seq $s --run r9s-$s --rule perq --dtag=-perq && $P table --run r9s-$s --level 1e-7; } > "$L/r9-chain-$s.log" 2>&1
  tail -n 1 "$L/r9-chain-$s.log"
done
