#!/usr/bin/env bash
# Second pass (brief "pieces", lead's request of 2026-11-23): the dense count set of the features work
# (d_harris05_d12k_ow4_z19: 12,000 corners per km2 with direction, only in the count; triples stay at 5,000), with the
# direction filter and count (c64_f10n10, 2 m), 512 bins per piece; tune part only. Run-id suffix -cd12k.
#   bash scripts/aerial/pc_chain_cd12k.sh [pid to wait for]
# Pieces whose dense chunks are not extracted yet are skipped; the last two runs fill them.
set -uo pipefail
cd "$(dirname "$0")/../.."
export BOREAS_ROOT=${BOREAS_ROOT:-/home/leonard/git/ellipse-recog/data/boreas}
export WORK_ROOT=${WORK_ROOT:-/home/leonard/git/ellipse-recog/data/work}
[ $# -ge 1 ] && tail --pid="$1" -f /dev/null
LOCK=/home/leonard/git/ellipse-recog/scripts/tools/gpu_lock.sh
L=$WORK_ROOT/demos/aerial/pieces_logs
PY="env -u PYTHONPATH OMP_NUM_THREADS=8 nice -n 10 uv run python"
DIR=configs/aerial/ft/c64_f10n10.toml
DOPT="--map-dir harris05_d5k_ow4 --qvariant d_harris05_d5k_ow4_z19 --count-variant d_harris05_d12k_ow4_z19"
run() {
  local tag=$1; shift
  $LOCK shared scripts/tools/mem_run.sh 10 $PY scripts/aerial/pc_run.py --tag "$tag" "$@" >> "$L/$tag.log" 2>&1 \
    || echo "FAILED $tag"
}
run h5000_single_dircd12k_b512 --half 5000 --single --B 512 --order stable --strips 0 3 --config $DIR $DOPT
run h5000_single_dircd12k_b512_nim --half 5000 --single --exclude-flight --B 512 --order stable --strips 0 3 --config $DIR $DOPT
run h12500_p5_dircd12k_b512 --half 12500 --size 5000 --B 512 --order stable --strips 0 3 --config $DIR $DOPT --piece-dirs
run h24800_p5o200_dircd12k_b512 --half 24800 --size 5000 --overlap 200 --B 512 --order stable --strips 0 3 --config $DIR $DOPT --piece-dirs
run h12500_p5_dircd12k_b512 --half 12500 --size 5000 --B 512 --order stable --strips 0 3 --config $DIR $DOPT --piece-dirs
run h24800_p5o200_dircd12k_b512 --half 24800 --size 5000 --overlap 200 --B 512 --order stable --strips 0 3 --config $DIR $DOPT --piece-dirs
