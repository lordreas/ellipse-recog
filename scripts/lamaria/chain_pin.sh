#!/bin/bash
# Log runs of OKVIS2-X one after the other, pinned to two processor cores (taskset) and therefore outside the shared
# lock (the rule of the brief: the lock is for GPU jobs and jobs with more than 2 threads; a log run of a 20-minute
# sequence takes about an hour, longer than a lock hold may last). Memory limit 16 GB.
# Usage: scripts/lamaria/chain_pin.sh <log file> <cpu list, e.g. 12,13> <sequence> ...
HERE=$(cd "$(dirname "$0")" && pwd)
MAIN=${MAIN_CHECKOUT:-/home/leonard/git/ellipse-recog}
LOG=$1; CPUS=$2; shift 2
for seq in "$@"; do
  echo "$(date +%T) $seq log start (cores $CPUS)" >> "$LOG"
  if "$MAIN/scripts/tools/mem_run.sh" 16 taskset -c "$CPUS" nice -n 5 "$HERE/run_okvis.sh" "$seq" log "" auto >> "$LOG" 2>&1; then
    "$HERE/py.sh" "$HERE/traj_check.py" "$seq" --mode log > /dev/null 2>> "$LOG"
    "$MAIN/scripts/tools/mem_run.sh" 10 "$HERE/py.sh" "$HERE/prep.py" "$seq" --mode log >> "$LOG" 2>&1
    echo "$(date +%T) $seq log done" >> "$LOG"
  else
    echo "$(date +%T) $seq log FAILED" >> "$LOG"
  fi
done
echo "$(date +%T) chain end" >> "$LOG"
