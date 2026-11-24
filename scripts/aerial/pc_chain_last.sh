#!/usr/bin/env bash
# Last queue (lead's order of 2026-11-24, tune part only), after the given process (D5c) ends:
# evaluate D5c (single images, 2.5 m, 2,460 km2) on the processor while D5e runs on the GPU (single images, 2.5 m,
# 625 km2, 2,048 bins per piece), then evaluate D5e.
#   bash scripts/aerial/pc_chain_last.sh [pid to wait for]
set -uo pipefail
cd "$(dirname "$0")/../.."
export BOREAS_ROOT=${BOREAS_ROOT:-/home/leonard/git/ellipse-recog/data/boreas}
export WORK_ROOT=${WORK_ROOT:-/home/leonard/git/ellipse-recog/data/work}
[ $# -ge 1 ] && tail --pid="$1" -f /dev/null
LOCK=/home/leonard/git/ellipse-recog/scripts/tools/gpu_lock.sh
L=$WORK_ROOT/demos/aerial/pieces_logs
PY="env -u PYTHONPATH OMP_NUM_THREADS=8 nice -n 10 uv run python"
M="scripts/tools/mem_run.sh 10 env -u PYTHONPATH uv run python"
CAL=pc-decide-h5000_single_dircd12k_h25_b512 bash scripts/aerial/pc_evaluate.sh h24800_p5o200_dircd12k_h25_b512 \
  pc-tune-B24.8km-P5o200-dircd12k-h25 >> "$L/eval_h24800_p5o200_dircd12k_h25_b512.log" 2>&1 &
$LOCK shared scripts/tools/mem_run.sh 10 $PY scripts/aerial/pc_run.py --tag h12500_p5_dircd12k_h25_b2048 --half 12500 \
  --size 5000 --B 2048 --order stable --strips 0 --config configs/aerial/ft/c64_h25_f10n10.toml --piece-dirs \
  --map-dir harris05_d5k_ow4 --qvariant d_harris05_d5k_ow4_z19 --count-variant d_harris05_d12k_ow4_z19 \
  >> "$L/h12500_p5_dircd12k_h25_b2048.log" 2>&1 || echo "FAILED D5e"
echo "D5e run done $(date +%T)" >> "$L/ahead.log"
$M scripts/aerial/pc_eval.py --tag h12500_p5_dircd12k_h25_b2048 --run pc-tune-B12.5km-P5-dircd12k-h25-b2048 \
  --B 8 128 512 2048 >> "$L/eval_h12500_p5_dircd12k_h25_b2048.log" 2>&1
$M scripts/aerial/pc_lists.py pc-tune-B12.5km-P5-dircd12k-h25-b2048-g512-s0 pc-tune-B12.5km-P5-dircd12k-h25-b2048-g2048-s0 \
  >> "$L/eval_h12500_p5_dircd12k_h25_b2048.log" 2>&1
echo "D5e evaluated $(date +%T)" >> "$L/ahead.log"
wait
