#!/usr/bin/env bash
# M1 of the hash levels (brief "levels"): level 2 alone on the single 100 km2 map, tune, single images, 512 bins;
# a sparse level 2 (compact3 objects, 8 neighbours) and a denser one (16 neighbours, query cap 8,192), both with the
# longest side of an object as the height in the key (key_z 1); their not-in-map controls; the per-query CSVs.
#   bash scripts/aerial/lv_m1.sh
set -uo pipefail
cd "$(dirname "$0")/../.."
export BOREAS_ROOT=${BOREAS_ROOT:-/home/leonard/git/ellipse-recog/data/boreas}
export WORK_ROOT=${WORK_ROOT:-/home/leonard/git/ellipse-recog/data/work}
LOCK=/home/leonard/git/ellipse-recog/scripts/tools/gpu_lock.sh
L=$WORK_ROOT/demos/aerial/pieces_logs
PY="env -u PYTHONPATH OMP_NUM_THREADS=3 nice -n 10 uv run python"
M="scripts/tools/mem_run.sh 10 $PY"
run() {
  local tag=$1; shift
  $LOCK shared scripts/tools/mem_run.sh 10 $PY scripts/aerial/lv_run.py --tag "$tag" --half 5000 --single "$@" \
    > "$L/$tag.log" 2>&1 || echo "FAILED $tag"
  tail -2 "$L/$tag.log"
}
C8="--rule compact3 --take2 8 --key-z 1"
C16="--rule compact3 --take2 16 --cap2 8192 --key-z 1"
run lv_h5000_c3t8z $C8
$M scripts/aerial/lv_eval.py --tag lv_h5000_c3t8z --run lv-tune-B5km-single-c3t8z --nhyp 100 1000
run lv_h5000_c3t16z $C16
$M scripts/aerial/lv_eval.py --tag lv_h5000_c3t16z --run lv-tune-B5km-single-c3t16z --nhyp 100 1000
run lv_h5000_nim_c3t8z $C8 --exclude-flight
$M scripts/aerial/lv_eval.py --tag lv_h5000_nim_c3t8z --run lv-tune-B5km-single-nim-c3t8z
run lv_h5000_nim_c3t16z $C16 --exclude-flight
$M scripts/aerial/lv_eval.py --tag lv_h5000_nim_c3t16z --run lv-tune-B5km-single-nim-c3t16z
