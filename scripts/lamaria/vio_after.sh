#!/bin/bash
# A plain VIO run (no log) of one sequence, pinned to two cores, after the process <pid> has ended (so that at most
# three OKVIS runs are active); then traj_check.py and prep.py of its state (mode vio).
# Usage: scripts/lamaria/vio_after.sh <log file> <pid to wait for> <cpu list> <sequence>
HERE=$(cd "$(dirname "$0")" && pwd)
MAIN=${MAIN_CHECKOUT:-/home/leonard/git/ellipse-recog}
LOG=$1; PID=$2; CPUS=$3; SEQ=$4
tail --pid="$PID" -f /dev/null
echo "$(date +%T) $SEQ vio start (cores $CPUS)" >> "$LOG"
if "$MAIN/scripts/tools/mem_run.sh" 16 taskset -c "$CPUS" nice -n 5 "$HERE/run_okvis.sh" "$SEQ" vio "" auto >> "$LOG" 2>&1; then
  "$HERE/py.sh" "$HERE/traj_check.py" "$SEQ" --mode vio > /dev/null 2>> "$LOG"
  "$MAIN/scripts/tools/mem_run.sh" 10 "$HERE/py.sh" "$HERE/prep.py" "$SEQ" --mode vio >> "$LOG" 2>&1
  echo "$(date +%T) $SEQ vio done" >> "$LOG"
else
  echo "$(date +%T) $SEQ vio FAILED" >> "$LOG"
fi
