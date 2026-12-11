#!/bin/bash
# OKVIS2-X runs one after the other; each run takes the shared lock on its own (so that exclusive jobs of other agents
# can start between runs) and runs under a memory limit of 16 GB.
# Usage: scripts/lamaria/chain_okvis.sh <log file> <job> ...   job = sequence:mode[:tag[:component,component...]]
# A vio run is followed by traj_check.py and prep.py; a job whose component map is missing is skipped.
HERE=$(cd "$(dirname "$0")" && pwd)
MAIN=${MAIN_CHECKOUT:-/home/leonard/git/ellipse-recog}
LOG=$1; shift
for job in "$@"; do
  IFS=: read -r seq mode tag comps <<< "$job"
  IFS=, read -r -a carr <<< "$comps"
  ok=1
  for c in "${carr[@]}"; do
    [ -f "$MAIN/data/work/demos/lamaria/okvis/$c/vio/raw/final_map.g2o" ] || { echo "$(date +%T) $job skipped: no map of $c" >> "$LOG"; ok=0; }
  done
  [ $ok = 1 ] || continue
  echo "$(date +%T) $job start" >> "$LOG"
  if "$MAIN/scripts/tools/gpu_lock.sh" shared "$MAIN/scripts/tools/mem_run.sh" 16 \
       "$HERE/run_okvis.sh" "$seq" "$mode" "$tag" auto "${carr[@]}" >> "$LOG" 2>&1; then
    if [ "$mode" = vio ] && [ -z "$tag" ]; then
      "$HERE/py.sh" "$HERE/traj_check.py" "$seq" --mode vio > /dev/null 2>> "$LOG"
      "$MAIN/scripts/tools/mem_run.sh" 10 "$HERE/py.sh" "$HERE/prep.py" "$seq" >> "$LOG" 2>&1
    fi
    echo "$(date +%T) $job done" >> "$LOG"
  else
    echo "$(date +%T) $job FAILED" >> "$LOG"
  fi
done
echo "$(date +%T) chain end" >> "$LOG"
