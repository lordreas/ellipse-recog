#!/usr/bin/env bash
# Landmark parts of ours for plan_1000.json without holding the GPU lock (lead's rule of 2026-12-08 22:00): the
# front-end runs on the processor (its top view uses a few GPU kernels, GPU use about 0%), so the lock is not taken.
# Per plan key: the missing landmark-cache frames in 4 processes beside each other (fullscale.py ours_extract), then
# one map build per process (fullscale.py ours_parts --max 1; cache hits only).
# usage: ours1000c.sh "<query sets>" [pid to wait for]
set -uo pipefail
here="$(cd "$(dirname "$0")" && pwd)"
main=/home/leonard/git/ellipse-recog
logd="$main/data/work/demos/baseline_scale/logs"; mkdir -p "$logd"
cd "$here"
if [ -n "${2:-}" ]; then while kill -0 "$2" 2>/dev/null; do sleep 20; done; fi
run() { nice -n 5 "$main/scripts/tools/mem_run.sh" 10 env -u PYTHONPATH WORK_ROOT=$main/data/work BS_PLAN=plan_1000.json \
  OMP_NUM_THREADS=1 "$@"; }
for q in ${1:-nclt0204 kitti00}; do
  pids=()
  for k in 0 1 2 3; do
    run taskset -c $((3 + k)) "$main/.venv/bin/python" fullscale.py ours_extract --qset "$q" --k $k --n 4 >> "$logd/o1000_$q.log" 2>&1 & pids+=($!)
  done
  for p in "${pids[@]}"; do wait "$p"; done
  for k in $(seq 1 200); do
    run taskset -c 3-5 "$main/.venv/bin/python" fullscale.py ours_parts --qset "$q" --max 1 >> "$logd/o1000_$q.log" 2>&1 \
      || echo "exit $?" >> "$logd/o1000_$q.log"
    if tail -n 1 "$logd/o1000_$q.log" | grep -q "ours parts done"; then break; fi
  done
  echo "$(date '+%F %T') $q ours parts complete" >> "$logd/o1000.log"
done
echo "o1000c end $(date)" >> "$logd/o1000.log"
