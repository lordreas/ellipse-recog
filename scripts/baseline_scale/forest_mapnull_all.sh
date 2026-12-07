#!/usr/bin/env bash
# Every pair of forest_mapnull.py (development pairs first), one job after the other: shared GPU lock, 10 GB, 4 cores.
set -uo pipefail
here="$(cd "$(dirname "$0")" && pwd)"
main=/home/leonard/git/ellipse-recog
logd="$main/data/work/demos/baseline_scale/logs"; mkdir -p "$logd"
cd "$here"
pairs="wp:q04_m03 df:c1_2023-10 wp:q01_m02 wp:q01_m03 wp:q01_m04 wp:q02_m01 wp:q02_m03 wp:q02_m04 wp:q03_m01 wp:q03_m02
wp:q03_m04 wp:q04_m01 wp:q04_m02 df:c1_2024-07 df:d2_2023-10 df:d2_2024-07 df:m2_2023-10 df:m2_2024-07"
for p in $pairs; do
  "$main/scripts/tools/gpu_lock.sh" shared "$main/scripts/tools/mem_run.sh" 10 env -u PYTHONPATH OMP_NUM_THREADS=3 \
    taskset -c 0-3 "$main/.venv/bin/python" forest_mapnull.py run --pair "$p" > "$logd/fmn_${p/:/_}.log" 2>&1
  echo "$(date '+%F %T') $p exit $? $(tail -n 1 "$logd/fmn_${p/:/_}.log" | cut -c1-150)" >> "$logd/fmn_all.log"
done
echo "fmn_all end $(date)" >> "$logd/fmn_all.log"
