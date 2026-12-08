#!/usr/bin/env bash
# One ours landmark part (fullscale.py ours_parts --only), unbuffered log: ours_one.sh <query set> <name substring> [GB]
set -uo pipefail
here="$(cd "$(dirname "$0")" && pwd)"
main=/home/leonard/git/ellipse-recog
logd="$main/data/work/demos/baseline_scale/logs"
cd "$here"
"$main/scripts/tools/gpu_lock.sh" shared "$main/scripts/tools/mem_run.sh" "${3:-10}" env -u PYTHONPATH WORK_ROOT=$main/data/work \
  BS_PLAN=plan_1000.json OMP_NUM_THREADS=3 taskset -c 3-5 "$main/.venv/bin/python" -u fullscale.py ours_parts --qset "$1" \
  --only "$2" > "$logd/o1000_one_$2.log" 2>&1
echo "rc $?"
grep -v -i warn "$logd/o1000_one_$2.log" | tail -n 6 | cut -c1-200
