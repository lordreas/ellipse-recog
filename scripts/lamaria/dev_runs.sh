#!/bin/bash
# Development variants of ours, one after the other, each under the shared lock (GPU, at most 10 GB) and a memory
# limit. Usage: scripts/lamaria/dev_runs.sh <log file> "<variant> <units...> -- <--set values...>" ...
HERE=$(cd "$(dirname "$0")" && pwd)
MAIN=${MAIN_CHECKOUT:-/home/leonard/git/ellipse-recog}
LOG=$1; shift
for job in "$@"; do
  read -r -a parts <<< "$job"
  var=${parts[0]}; units=(); sets=(); seen=0
  for p in "${parts[@]:1}"; do
    if [ "$p" = "--" ]; then seen=1; continue; fi
    if [ $seen = 0 ]; then units+=("$p"); else sets+=("$p"); fi
  done
  echo "$(date +%T) $var start" >> "$LOG"
  "$MAIN/scripts/tools/gpu_lock.sh" shared "$MAIN/scripts/tools/mem_run.sh" 12 "$HERE/py.sh" "$HERE/ours.py" run \
    "${units[@]}" --variant "$var" --set "${sets[@]}" >> "$LOG" 2>&1
  "$HERE/py.sh" "$HERE/evaluate.py" label "ours/$var" "${units[@]}" >> "$LOG" 2>&1
  "$HERE/py.sh" "$HERE/dev_diag.py" "$var" "${units[@]}" >> "$LOG" 2>&1
  echo "$(date +%T) $var end" >> "$LOG"
done
echo "$(date +%T) runs end" >> "$LOG"
