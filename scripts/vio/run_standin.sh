#!/bin/bash
# Stand-in export: run the older, read-only okvis2 binary on one EuRoC sequence (headless shim for cv::imshow).
# Outputs (trajectory csv, final map csv, g2o graph) go to data/work/demos/euroc/standin/<SEQ>/mav0/.
# Usage: scripts/vio/run_standin.sh V1_01_easy
set -e
SEQ=$1
REPO=$(cd "$(dirname "$0")/../.." && pwd)
SRC=$REPO/data/datasets/euroc/$SEQ/mav0
OUT=$REPO/data/work/demos/euroc/standin/$SEQ/mav0
mkdir -p "$OUT"
for d in cam0 cam1 imu0; do ln -sfn "$SRC/$d" "$OUT/$d"; done
cd "$OUT"
OMP_NUM_THREADS=2 LD_PRELOAD=$REPO/data/work/demos/euroc/standin/shim/libnoshow.so \
  /home/leonard/git/okvis2/build/okvis_app_synchronous "$REPO/configs/euroc/okvis2_standin.yaml" "$OUT" \
  > "$OUT/../okvis.log" 2>&1
echo "$SEQ done"
