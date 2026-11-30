#!/usr/bin/env bash
# Round 7 of the agent "desc" (docs/sat_desc.md section 15): D1 rules on the round-6 single-corner lists (CPU).
set -uo pipefail
cd "$(dirname "$0")/../.."
export WORK_ROOT=${WORK_ROOT:-/home/leonard/git/ellipse-recog/data/work}
L=$WORK_ROOT/demos/aerial/desc/logs
PY="env -u PYTHONPATH OMP_NUM_THREADS=2 .venv/bin/python"
for s in AMvalley01 AMtown02 AMtown01-tune; do
  scripts/tools/mem_run.sh 8 $PY scripts/aerial/ds_r7_d1.py --seq $s > "$L/r7-d1-$s.log" 2>&1 &
done
wait
grep -h -E "Traceback|Error" "$L"/r7-d1-*.log | head -3
$PY scripts/aerial/ds_r7_table.py
