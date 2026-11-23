#!/usr/bin/env bash
# Second pass (brief "pieces", lead's requests of 2026-11-23): the dense count set of the features work
# (d_harris05_d12k_ow4_z19: 12,000 corners per km2 with direction, only in the count; the triples stay at 5,000), the
# direction filter and count (2 m), 512 bins per piece; single images with c64_f10n10, strips of 7 with c64_q4k_f10n10
# (query cap 4,096); tune part only. Run-id suffix -cd12k (strips: -cd12kq4k).
#   bash scripts/aerial/pc_chain_cd12k.sh [pid to wait for]
# Pieces whose dense chunks are not extracted yet are skipped; the last runs fill them.
set -uo pipefail
cd "$(dirname "$0")/../.."
export BOREAS_ROOT=${BOREAS_ROOT:-/home/leonard/git/ellipse-recog/data/boreas}
export WORK_ROOT=${WORK_ROOT:-/home/leonard/git/ellipse-recog/data/work}
[ $# -ge 1 ] && tail --pid="$1" -f /dev/null
LOCK=/home/leonard/git/ellipse-recog/scripts/tools/gpu_lock.sh
L=$WORK_ROOT/demos/aerial/pieces_logs
PY="env -u PYTHONPATH OMP_NUM_THREADS=8 nice -n 10 uv run python"
C0=configs/aerial/ft/c64_f10n10.toml
C3=configs/aerial/ft/c64_q4k_f10n10.toml
DOPT="--map-dir harris05_d5k_ow4 --qvariant d_harris05_d5k_ow4_z19 --count-variant d_harris05_d12k_ow4_z19"
run() {
  local tag=$1; shift
  $LOCK shared scripts/tools/mem_run.sh 10 $PY scripts/aerial/pc_run.py --tag "$tag" "$@" >> "$L/$tag.log" 2>&1 \
    || echo "FAILED $tag"
}
both() {   # half, size/overlap arguments, tag stem
  local h=$1 tag=$2; shift 2
  run ${tag}_dircd12k_b512 --half $h "$@" --B 512 --order stable --strips 0 --config $C0 $DOPT
  run ${tag}_dircd12kq4k_b512 --half $h "$@" --B 512 --order stable --strips 3 --config $C3 $DOPT
}
both 5000 h5000_single --single
both 5000 h5000_single_nim --single --exclude-flight
both 12500 h12500_p5 --size 5000 --piece-dirs
both 24800 h24800_p5o200 --size 5000 --overlap 200 --piece-dirs
both 12500 h12500_p5 --size 5000 --piece-dirs
both 24800 h24800_p5o200 --size 5000 --overlap 200 --piece-dirs
