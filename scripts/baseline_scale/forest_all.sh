#!/usr/bin/env bash
# Forest bench of the baselines (forest.py), one job after the other: shared GPU lock, 10 GB, 4 cores.
set -uo pipefail
here="$(cd "$(dirname "$0")" && pwd)"
main=/home/leonard/git/ellipse-recog
logd="$main/data/work/demos/baseline_scale/logs"; mkdir -p "$logd"
cd "$here"
for job in "wp bevplace" "df bevplace" "wp sc" "df sc"; do
  set -- $job
  "$main/scripts/tools/gpu_lock.sh" shared "$main/scripts/tools/mem_run.sh" 10 env -u PYTHONPATH OMP_NUM_THREADS=1 \
    taskset -c 0-3 "$main/.venv/bin/python" forest.py "$1" --method "$2" >> "$logd/forest_$1_$2.log" 2>&1
  echo "forest $1 $2 exit $?" >> "$logd/forest_all.log"
done
"$main/.venv/bin/python" forest.py table > "$logd/forest_table.log" 2>&1
echo "forest_all end $(date)" >> "$logd/forest_all.log"
