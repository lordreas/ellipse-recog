#!/usr/bin/env bash
# Task 1 runs (fullscale.py run): every (method, query set, row), one job at a time, then the report.
# BEVPlace++ under the 24 GB rule, Scan Context and EgoNN under 10 GB; GPU jobs under the shared lock; 4 cores.
# usage: run_scale.sh [methods...]      default: bevplace sc egonn
set -uo pipefail
here="$(cd "$(dirname "$0")" && pwd)"
main=/home/leonard/git/ellipse-recog
logd="$main/data/work/demos/baseline_scale/logs"; mkdir -p "$logd"
cd "$here"
methods="${*:-bevplace sc egonn}"
for m in $methods; do
  py="$main/.venv/bin/python"; mem=10; envs=(OMP_NUM_THREADS=4); gpu=1
  case "$m" in
    bevplace) mem=24 ;;
    sc) gpu=0 ;;
    egonn) py="$main/data/work/demos/spires_baselines/env/me_gpu/bin/python"; envs+=(EGONN_DEVICE=cuda) ;;
  esac
  for q in kitti00 kitti05 dcc02 nclt0204 nclt0317; do
    for row in all car; do
      log="$logd/run_${q}_${row}_${m}.log"
      cmd=("$main/scripts/tools/mem_run.sh" "$mem" env -u PYTHONPATH "${envs[@]}" taskset -c 0-3 "$py" fullscale.py run
           --qset "$q" --row "$row" --method "$m")
      if [ "$gpu" = 1 ]; then "$main/scripts/tools/gpu_lock.sh" shared "${cmd[@]}" > "$log" 2>&1; else "${cmd[@]}" > "$log" 2>&1; fi
      echo "$(date '+%F %T') $q $row $m exit $? $(tail -n 1 "$log" | cut -c1-200)" >> "$logd/run_scale.log"
    done
  done
done
env -u PYTHONPATH "$main/.venv/bin/python" report.py > "$logd/report.log" 2>&1
echo "run_scale end $(date)" >> "$logd/run_scale.log"
