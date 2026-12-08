#!/usr/bin/env bash
# Runs on plan_1000.json (fullscale.py run, BS_PLAN=plan_1000.json): every (method, query set), one job at a time.
# GPU jobs under the exclusive lock (times are reported); 10 GB; 3 cores. BEVPlace++ with on-demand parts (Argoverse 2):
# pass 1 lists the first candidates without stored local features, `ondemand` computes them, pass 2 is the run.
# usage: run1000.sh "<methods>" "<query sets>"
set -uo pipefail
here="$(cd "$(dirname "$0")" && pwd)"
main=/home/leonard/git/ellipse-recog
logd="$main/data/work/demos/baseline_scale/logs"; mkdir -p "$logd"
runs="$main/data/work/demos/baseline_scale/runs1000"
cd "$here"
for m in ${1:-bevplace sc}; do
  py="$main/.venv/bin/python"; envs=(BS_PLAN=plan_1000.json OMP_NUM_THREADS=3); gpu=1
  case "$m" in
    sc) gpu=0 ;;
    egonn) py="$main/data/work/demos/spires_baselines/env/me_gpu/bin/python"; envs+=(EGONN_DEVICE=cuda) ;;
  esac
  for q in ${2:-kitti00 dcc02 nclt0204}; do
    log="$logd/r1000_${q}_${m}.log"
    cmd=("$main/scripts/tools/mem_run.sh" 10 env -u PYTHONPATH WORK_ROOT=$main/data/work "${envs[@]}" taskset -c 0-2 "$py" fullscale.py run
         --qset "$q" --row all --method "$m")
    for pass in 1 2; do
      if [ "$gpu" = 1 ]; then "$main/scripts/tools/gpu_lock.sh" exclusive "${cmd[@]}" >> "$log" 2>&1; else "${cmd[@]}" >> "$log" 2>&1; fi
      need="$runs/${q}_all_${m}.need.json"
      if [ "$m" = bevplace ] && [ -e "$need" ] && [ ! -e "$runs/${q}_all_${m}.jsonl" ]; then
        "$main/scripts/tools/gpu_lock.sh" shared "$main/scripts/tools/mem_run.sh" 10 env -u PYTHONPATH WORK_ROOT=$main/data/work \
          "${envs[@]}" taskset -c 0-2 "$py" fullscale.py ondemand --need "$need" >> "$log" 2>&1
        mv "$need" "$need.done"
      else
        break
      fi
    done
    echo "$(date '+%F %T') $q $m exit $? $(tail -n 1 "$log" | cut -c1-200)" >> "$logd/r1000.log"
  done
done
echo "r1000 end $(date)" >> "$logd/r1000.log"
