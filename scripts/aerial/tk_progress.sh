#!/usr/bin/env bash
# Progress of the k-tuple piece runs (brief "tuples"): pieces done per running tag and the last piece line.
#   bash scripts/aerial/tk_progress.sh
set -uo pipefail
L=${WORK_ROOT:-/home/leonard/git/ellipse-recog/data/work}/demos/aerial/tk_logs
for p in $(pgrep -f "python3 scripts/aerial/tk_run.py"); do
  tag=$(ps -o args= -p "$p" | grep -o -- '--tag [^ ]*' | cut -d' ' -f2)
  [ -z "$tag" ] && continue
  n=$(grep -c ' s0: ' "$L/$tag.log")
  last=$(grep ' s0: ' "$L/$tag.log" | tail -1 | cut -c1-120)
  echo "$tag: $n pieces done; $last"
done
date
