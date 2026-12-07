#!/usr/bin/env bash
# Row B test pairs (U's extractor with its frozen car values on the raw Wild-Places submaps), each once.
set -uo pipefail
here="$(cd "$(dirname "$0")" && pwd)"
main=/home/leonard/git/ellipse-recog
logd="$main/data/work/demos/baseline_scale/logs"
cd "$here"
for p in q01_m02 q01_m03 q01_m04 q02_m01 q02_m03 q02_m04 q03_m01 q03_m02 q03_m04 q04_m01 q04_m02; do
  "$main/scripts/tools/gpu_lock.sh" shared "$main/scripts/tools/mem_run.sh" 10 env -u PYTHONPATH OMP_NUM_THREADS=3 \
    taskset -c 0-3 "$main/.venv/bin/python" -u forest_mapnull.py run --pair "wpb-car:$p" > "$logd/fmnb_$p.log" 2>&1
  echo "$(date '+%F %T') wpb-car:$p exit $? $(tail -n 1 "$logd/fmnb_$p.log" | cut -c1-150)" >> "$logd/fmn_b.log"
done
echo "fmn_b end $(date)" >> "$logd/fmn_b.log"
