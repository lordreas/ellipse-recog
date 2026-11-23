#!/usr/bin/env bash
# Longer strips (brief "pieces", step 6; tune part only): strips of 15 and 31 images (--strips 7 15) on the single
# 100 km2 map with direction, and its not-in-map control (single map: no piece margin limit).
#   bash scripts/aerial/pc_chain_strips.sh
set -uo pipefail
cd "$(dirname "$0")/../.."
export BOREAS_ROOT=${BOREAS_ROOT:-/home/leonard/git/ellipse-recog/data/boreas}
export WORK_ROOT=${WORK_ROOT:-/home/leonard/git/ellipse-recog/data/work}
LOCK=/home/leonard/git/ellipse-recog/scripts/tools/gpu_lock.sh
L=$WORK_ROOT/demos/aerial/pieces_logs
PY="env -u PYTHONPATH OMP_NUM_THREADS=8 nice -n 10 uv run python"
DIR=configs/aerial/ft/c64_f10n10.toml
DOPT="--map-dir harris05_d5k_ow4 --qvariant d_harris05_d5k_ow4_z19"
run() {
  local tag=$1; shift
  $LOCK shared scripts/tools/mem_run.sh 10 $PY scripts/aerial/pc_run.py --tag "$tag" "$@" > "$L/$tag.log" 2>&1 \
    || echo "FAILED $tag"
}
run h5000_single_dir_b512_long --half 5000 --single --B 512 --order stable --strips 7 15 --config $DIR $DOPT
run h5000_single_dir_b512_long_nim --half 5000 --single --exclude-flight --B 512 --order stable --strips 7 15 \
  --config $DIR $DOPT
