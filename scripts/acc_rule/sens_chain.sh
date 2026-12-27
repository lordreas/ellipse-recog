#!/usr/bin/env bash
# Sensitivity of the accumulated query (acc_sens.py): landmark files of the long windows from the NAS (two streams,
# processor), meanwhile the runs that need no new landmark file under the shared GPU lock; then the long windows.
set -uo pipefail
W="$(cd "$(dirname "$0")/../.." && pwd)"
M=/home/leonard/git/ellipse-recog
PY="env -u PYTHONPATH $M/.venv/bin/python $W/scripts/acc_rule/acc_sens.py"
LOG=/media/leonard/T9/ellipse-recog/acc_rule/logs
$M/scripts/tools/mem_run.sh 8 $PY prep --set nclt >> $LOG/prep_nclt.log 2>&1 &
p1=$!
$M/scripts/tools/mem_run.sh 8 $PY prep --set mulran >> $LOG/prep_mulran.log 2>&1 &
p2=$!
run() { $M/scripts/tools/gpu_lock.sh shared $M/scripts/tools/mem_run.sh 12 $PY run --var "$1" --val "$2" --set "$3" >> $LOG/sens.log 2>&1; }
for s in nclt mulran; do run default default $s; done
for vv in "cap 32" "cap 48" "cap 96" "cap 128" "window 30" "window 45" "maxq 1000" "maxq 1500"; do
  for s in nclt mulran; do run $vv $s; done
done
wait $p2
for vv in "window 90" "window 120"; do run $vv mulran; done
wait $p1
for vv in "window 90" "window 120"; do run $vv nclt; done
$PY table >> $LOG/sens.log 2>&1
echo "sens chain done $(date)" >> $LOG/sens.log
