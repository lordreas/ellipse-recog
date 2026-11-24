#!/usr/bin/env bash
# Tail-ordered lists of 1,000 (suffix -ordnfa) for report runs, offline from the stored groups (no GPU):
#   bash scripts/aerial/pc_order_report.sh 0 dircd12k       # single images of the reported variant (2 m)
#   bash scripts/aerial/pc_order_report.sh 3 dircd12kq4k    # strips of the reported variant
#   bash scripts/aerial/pc_order_report.sh 0 dircd12k-h25   # single images of variant 2 (2.5 m)
# 100 km2: the map and its control map (two runs); 625 and 2,460 km2: the run and its control by omission.
set -uo pipefail
cd "$(dirname "$0")/../.."
export WORK_ROOT=${WORK_ROOT:-/home/leonard/git/ellipse-recog/data/work}
S=$1
N=$2
SIZES=${3:-"100 625 2460"}
M="scripts/tools/mem_run.sh 10 env -u PYTHONPATH OMP_NUM_THREADS=4 uv run python scripts/aerial/pc_order.py --strip $S --B 512 --no-eval"
for A in $SIZES; do
  case $A in
    100)
      $M --tags rep_h5000_single_$N-s$S --write rep_h5000_single_$N-s$S:ordnfa:pc-report-B5km-single-$N
      $M --tags rep_h5000_single_nim_$N-s$S --write rep_h5000_single_nim_$N-s$S:ordnfa:pc-report-B5km-single-$N-nimmap ;;
    625)
      $M --tags rep_h12500_p5_$N-s$S --write rep_h12500_p5_$N-s$S:ordnfa:pc-report-B12.5km-P5-$N ;;
    2460)
      $M --tags rep_h24800_p5o200_$N-s$S --write rep_h24800_p5o200_$N-s$S:ordnfa:pc-report-B24.8km-P5o200-$N ;;
  esac
done
