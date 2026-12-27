#!/usr/bin/env bash
# Short-road queries for k = 1 (repair A as stored), then for every k whose nine odometry files exist
# (waits at most 3 h for the files of odo_chain.sh).
set -uo pipefail
W="$(cd "$(dirname "$0")/../.." && pwd)"
M=/home/leonard/git/ellipse-recog
PY="env -u PYTHONPATH $M/.venv/bin/python $W/scripts/acc_rule/rt_k.py"
LOG=/media/leonard/T9/ellipse-recog/acc_rule/logs
O=/media/leonard/T9/ellipse-recog/acc_rule/odo
run() { $M/scripts/tools/gpu_lock.sh shared $M/scripts/tools/mem_run.sh 12 $PY --k "$1" >> $LOG/rt_k.log 2>&1; }
run 1
for k in 0.5 2 0.75 1.5; do
  for t in $(seq 1 360); do [ "$(ls $O/k$k/rel_*.npy 2>/dev/null | wc -l)" -ge 9 ] && break; sleep 30; done
  run $k
done
echo "rt_k chain done $(date)" >> $LOG/rt_k.log
