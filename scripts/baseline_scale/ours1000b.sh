#!/usr/bin/env bash
# Landmark parts of ours for plan_1000.json (fullscale.py ours_parts): one part per process (10 GB each), up to 6
# processes one after the other inside one hold of the shared GPU lock (fewer waits in the lock queue).
# usage: ours1000b.sh "<query sets>"
set -uo pipefail
here="$(cd "$(dirname "$0")" && pwd)"
main=/home/leonard/git/ellipse-recog
logd="$main/data/work/demos/baseline_scale/logs"; mkdir -p "$logd"
cd "$here"
for q in ${1:-kitti00 dcc02 nclt0204}; do
  for k in $(seq 1 100); do
    "$main/scripts/tools/gpu_lock.sh" shared bash -c "
      for i in 1 2 3 4 5 6; do
        $main/scripts/tools/mem_run.sh 10 env -u PYTHONPATH WORK_ROOT=$main/data/work BS_PLAN=plan_1000.json \
          OMP_NUM_THREADS=3 taskset -c 3-5 $main/.venv/bin/python fullscale.py ours_parts --qset $q --max 1 \
          >> $logd/o1000_$q.log 2>&1 || echo exit \$? >> $logd/o1000_$q.log
        tail -n 1 $logd/o1000_$q.log | grep -q 'ours parts done' && break
      done"
    if tail -n 1 "$logd/o1000_$q.log" | grep -q "ours parts done"; then break; fi
  done
done
echo "o1000 end $(date)" >> "$logd/o1000.log"
