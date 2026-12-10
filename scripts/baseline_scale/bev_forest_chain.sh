#!/usr/bin/env bash
# BEVPlace++ forest training runs, one after the other, each in resumable pieces of at most 15 minutes under the
# shared GPU lock (bev_forest_train.py train --minutes 13: checkpoint, release the lock, continue).
# Usage: bev_forest_chain.sh <cross-session 0|1> <run:set:start:lr:epochs> [...]   (from the repository root)
# A stage-2 set name contains a colon (map:V-03); write it with '=' in the spec (map=V-03).
set -uo pipefail
cd "$(dirname "$0")/../.."
export WORK_ROOT=/home/leonard/git/ellipse-recog/data/work BOREAS_ROOT=/home/leonard/git/ellipse-recog/data/boreas
export OMP_NUM_THREADS=4
T=/home/leonard/git/ellipse-recog/scripts/tools
RUNS=/home/leonard/git/ellipse-recog/data/work/demos/baseline_scale/bevforest/runs
cross=$1; shift
for spec in "$@"; do
  IFS=: read -r run set start lr epochs <<< "$spec"
  set="${set/=/:}"
  fails=0
  for k in $(seq 1 100); do
    [ -f "$RUNS/$run/.done" ] && break
    if $T/mem_run.sh 10 $T/gpu_lock.sh shared nice -n 10 env -u PYTHONPATH uv run python \
        scripts/baseline_scale/bev_forest_train.py train --run "$run" --set "$set" --start "$start" --lr "$lr" \
        --epochs "$epochs" --cross-session "$cross" --minutes 13; then
      fails=0
    else
      fails=$((fails + 1)); echo "$(date '+%F %T') piece of $run failed ($fails)"
      [ $fails -ge 3 ] && { echo "$(date '+%F %T') three failures in a row: $run stopped"; break; }
    fi
  done
  echo "$(date '+%F %T') $run: $( [ -f "$RUNS/$run/.done" ] && echo finished || echo not finished )"
done
