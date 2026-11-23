#!/usr/bin/env bash
# The last queue of the night (lead's order of 2026-11-24), after the given process ends:
# D4a report strips at 100 and 625 km2; D5a third pass on TUNE (single images, lookup tolerance 2.5 m, dense count,
# 625 km2; lists of 1,000 and control); D4b report strips at 2,460 km2.
#   bash scripts/aerial/pc_chain_final.sh [pid to wait for]
set -uo pipefail
cd "$(dirname "$0")/../.."
export BOREAS_ROOT=${BOREAS_ROOT:-/home/leonard/git/ellipse-recog/data/boreas}
export WORK_ROOT=${WORK_ROOT:-/home/leonard/git/ellipse-recog/data/work}
[ $# -ge 1 ] && tail --pid="$1" -f /dev/null
L=$WORK_ROOT/demos/aerial/pieces_logs
bash scripts/aerial/pc_report_sizes.sh second 3 "100 625" >> "$L/report_second_s3.log" 2>&1
LOCK=/home/leonard/git/ellipse-recog/scripts/tools/gpu_lock.sh
PY="env -u PYTHONPATH OMP_NUM_THREADS=8 nice -n 10 uv run python"
$LOCK shared scripts/tools/mem_run.sh 10 $PY scripts/aerial/pc_run.py --tag h12500_p5_dircd12k_h25_b512 --half 12500 \
  --size 5000 --B 512 --order stable --strips 0 --config configs/aerial/ft/c64_h25_f10n10.toml --piece-dirs \
  --map-dir harris05_d5k_ow4 --qvariant d_harris05_d5k_ow4_z19 --count-variant d_harris05_d12k_ow4_z19 \
  >> "$L/h12500_p5_dircd12k_h25_b512.log" 2>&1 || echo "FAILED D5a"
CAL=pc-decide-h5000_single_dircd12k_b512 bash scripts/aerial/pc_evaluate.sh h12500_p5_dircd12k_h25_b512 \
  pc-tune-B12.5km-P5-dircd12k-h25 >> "$L/eval_h12500_p5_dircd12k_h25_b512.log" 2>&1
echo "D5a done $(date +%T)" >> "$L/report_second_s3.log"
bash scripts/aerial/pc_report_sizes.sh second 3 2460 >> "$L/report_second_s3.log" 2>&1
