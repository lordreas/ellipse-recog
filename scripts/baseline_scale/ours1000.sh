#!/usr/bin/env bash
# Landmark parts of ours for plan_1000.json (fullscale.py ours_parts), 3 parts per GPU-lock hold (shared), 10 GB.
# usage: ours1000.sh "<query sets>" [only-substring]
set -uo pipefail
here="$(cd "$(dirname "$0")" && pwd)"
main=/home/leonard/git/ellipse-recog
logd="$main/data/work/demos/baseline_scale/logs"; mkdir -p "$logd"
cd "$here"
for q in ${1:-kitti00 dcc02 nclt0204}; do
  for k in $(seq 1 300); do
    "$main/scripts/tools/gpu_lock.sh" shared "$main/scripts/tools/mem_run.sh" 10 env -u PYTHONPATH WORK_ROOT=/home/leonard/git/ellipse-recog/data/work BS_PLAN=plan_1000.json \
      OMP_NUM_THREADS=3 taskset -c 3-5 "$main/.venv/bin/python" fullscale.py ours_parts --qset "$q" --max 1 \
      ${2:+--only "$2"} >> "$logd/o1000_$q.log" 2>&1
    rc=$?
    if [ "$rc" != 0 ]; then echo "exit $rc" >> "$logd/o1000_$q.log"; break; fi
    if tail -n 1 "$logd/o1000_$q.log" | grep -q "ours parts done"; then break; fi
  done
done
echo "o1000 end $(date)" >> "$logd/o1000.log"
