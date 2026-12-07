#!/usr/bin/env bash
# Task 1 of docs/wall_landmarks.md: wall-pixel rule without voxel normals, key point bench on four development sets.
set -euo pipefail
cd "$(dirname "$0")"
out="${MAIN_CHECKOUT:-/home/leonard/git/ellipse-recog}/data/work/demos/wall_landmarks/keypoints${ROUND:-}"
for s in ${SETS:-nclt kitti13 spires_keble spires_cc}; do
  [ -f "$out/$s.json" ] || ./job.sh "kp${ROUND:-}_$s" gpu ../selectivity/kp_bench.py run --set "$s" --n 150 --no-time \
      --wv "${WVS:-s10,s15,s10L6,s07L6,s10p2,s10L6l4}" --out "$out" || echo "failed $s"
done
echo task1 done
