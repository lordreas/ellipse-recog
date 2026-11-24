#!/usr/bin/env bash
# Quick level-2 engine tests at 25 km2 (tune, every 10th single image): lookup candidates and time per variant.
#   bash scripts/aerial/lv_m1_quick.sh
set -uo pipefail
cd "$(dirname "$0")/../.."
export BOREAS_ROOT=${BOREAS_ROOT:-/home/leonard/git/ellipse-recog/data/boreas}
export WORK_ROOT=${WORK_ROOT:-/home/leonard/git/ellipse-recog/data/work}
LOCK=/home/leonard/git/ellipse-recog/scripts/tools/gpu_lock.sh
L=$WORK_ROOT/demos/aerial/pieces_logs
PY="env -u PYTHONPATH OMP_NUM_THREADS=3 nice -n 10 uv run python"
run() {
  local tag=$1; shift
  $LOCK shared scripts/tools/mem_run.sh 10 $PY scripts/aerial/lv_run.py --tag "$tag" --half 2500 --single --every 10 \
    "$@" > "$L/$tag.log" 2>&1 || echo "FAILED $tag"
  tail -3 "$L/$tag.log"
}
run lvq_h2500_c3t8 --rule compact3 --take2 8
run lvq_h2500_c3t8z --rule compact3 --take2 8 --key-z 1
run lvq_h2500_c3t16z --rule compact3 --take2 16 --cap2 8192 --key-z 1
run lvq_h2500_c3t16s30z --rule compact3 --take2 16 --cap2 8192 --min-span2 30 --key-z 1
