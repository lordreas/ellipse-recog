#!/usr/bin/env bash
# Round 4, part B of the agent "desc" (docs/sat_desc.md section 12), on AMtown01 tune, AMtown02 and AMvalley01.
#   bash scripts/aerial/ds_r4_b.sh b1        # ORACLE count of true triples and pairs against chance (CPU, 6 jobs)
set -uo pipefail
cd "$(dirname "$0")/../.."
export WORK_ROOT=${WORK_ROOT:-/home/leonard/git/ellipse-recog/data/work}
L=$WORK_ROOT/demos/aerial/desc/logs
PY="env -u PYTHONPATH OMP_NUM_THREADS=2 .venv/bin/python"
case "$1" in
  b1)
    for k in 12 30; do
      for s in AMtown01-tune AMtown02 AMvalley01; do
        scripts/tools/mem_run.sh 6 $PY scripts/aerial/ds_r4_b1.py --seq $s --k $k > "$L/r4-b1-$s-$k.log" 2>&1 &
      done
    done
    wait
    tail -q -n 1 "$L"/r4-b1-*.log ;;
esac
