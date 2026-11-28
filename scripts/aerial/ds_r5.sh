#!/usr/bin/env bash
# Round 5 of the agent "desc": single-corner vote count (ORACLE), one configuration after the other (one CSV).
set -uo pipefail
cd "$(dirname "$0")/../.."
export WORK_ROOT=${WORK_ROOT:-/home/leonard/git/ellipse-recog/data/work}
L=$WORK_ROOT/demos/aerial/desc/logs
P="scripts/tools/mem_run.sh 10 env -u PYTHONPATH OMP_NUM_THREADS=4 .venv/bin/python scripts/aerial/ds_r5_single.py"
rm -f "$WORK_ROOT/demos/aerial/results/ds-r5-single.csv"
{
  for k in 12 30; do for s in AMtown01-tune AMtown02 AMvalley01; do $P --seq $s --k $k --half 12500; done; done
  for s in AMtown01-tune AMtown02 AMvalley01; do $P --seq $s --k 30 --half 24800; done
  for s in HKisland01 HKisland_GNSS01; do $P --seq $s --k 30 --half 11000 --area hkisland; done
  $P --seq VPAIR-even --k 30 --area vpair --qdet harris05_d30k_ow4_c2144
} > "$L/r5-single.log" 2>&1
grep -c Traceback "$L/r5-single.log"
