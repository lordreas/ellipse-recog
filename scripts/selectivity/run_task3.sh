#!/usr/bin/env bash
# Task 3: key point bench on four development sets, one job at a time.
set -euo pipefail
cd "$(dirname "$0")"
kd="${MAIN_CHECKOUT:-/home/leonard/git/ellipse-recog}/data/work/demos/selectivity/keypoints"
for s in ${SETS:-kitti13 nclt spires_keble spires_cc}; do
  [ -f "$kd/$s.json" ] || ./job.sh "kp_$s" gpu kp_bench.py run --set "$s" --n 150 || echo "failed $s"
done
echo task3 done
