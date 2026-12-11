#!/bin/bash
# Log runs of OKVIS2-X one after the other (mode log = VIO with the loop-closure log of the front-end; no components):
# the run gives the odometry state of both methods (its causal snapshots, prep.py --mode log) and the candidates of
# the OKVIS loop closure (raw/lc_log.csv). Each run takes the shared lock on its own, memory limit 16 GB.
# Usage: scripts/lamaria/chain_log.sh <log file> <sequence> ...
HERE=$(cd "$(dirname "$0")" && pwd)
MAIN=${MAIN_CHECKOUT:-/home/leonard/git/ellipse-recog}
LOG=$1; shift
for seq in "$@"; do
  echo "$(date +%T) $seq log start" >> "$LOG"
  if "$MAIN/scripts/tools/gpu_lock.sh" shared "$MAIN/scripts/tools/mem_run.sh" 16 \
       "$HERE/run_okvis.sh" "$seq" log "" auto >> "$LOG" 2>&1; then
    "$HERE/py.sh" "$HERE/traj_check.py" "$seq" --mode log > /dev/null 2>> "$LOG"
    "$MAIN/scripts/tools/mem_run.sh" 10 "$HERE/py.sh" "$HERE/prep.py" "$seq" --mode log >> "$LOG" 2>&1
    echo "$(date +%T) $seq log done" >> "$LOG"
  else
    echo "$(date +%T) $seq log FAILED" >> "$LOG"
  fi
done
echo "$(date +%T) chain end" >> "$LOG"
