#!/usr/bin/env bash
# Runs of the agent "key" (directions in the lookup key; docs/sat_key.md), TUNE part only. One step per call:
#   bash scripts/aerial/ky_runs.sh same100     # 100 km2 single map, single images, 2.5 m: no key (repeat) and 4 keys
# then scripts/aerial/ky_compare.py and scripts/aerial/pc_eval.py per tag.
set -uo pipefail
cd "$(dirname "$0")/../.."
export BOREAS_ROOT=${BOREAS_ROOT:-/home/leonard/git/ellipse-recog/data/boreas}
export WORK_ROOT=${WORK_ROOT:-/home/leonard/git/ellipse-recog/data/work}
LOCK=/home/leonard/git/ellipse-recog/scripts/tools/gpu_lock.sh
L=$WORK_ROOT/demos/aerial/pieces_logs
mkdir -p "$L"
PY="env -u PYTHONPATH OMP_NUM_THREADS=3 MKL_NUM_THREADS=3 nice -n 10 uv run python"
M="scripts/tools/mem_run.sh 10 env -u PYTHONPATH OMP_NUM_THREADS=3 uv run python"
DOPT="--map-dir harris05_d5k_ow4 --qvariant d_harris05_d5k_ow4_z19 --count-variant d_harris05_d12k_ow4_z19"
run() {   # tag, args...
  local tag=$1; shift
  $LOCK shared scripts/tools/mem_run.sh 10 $PY scripts/aerial/pc_run.py --tag "$tag" --gpu-gb 6 "$@" > "$L/$tag.log" \
    2>&1 || echo "FAILED $tag"
}
case "$1" in
  same100)    # sameness at 100 km2 (reference h5000_single_dircd12k_h25_b512 = pc-tune-B5km-single-dircd12k-h25)
    run ky_h5000_single_dircd12k_h25_b512_ref --half 5000 --single --B 512 --order stable --strips 0 \
      --config configs/aerial/ft/c64_h25_f10n10.toml $DOPT
    for K in kb kd kf12 kf15; do
      run ky_h5000_single_dircd12k_h25_${K}_b512 --half 5000 --single --B 512 --order stable --strips 0 \
        --config configs/aerial/ky/c64_h25_f10n10_${K}.toml $DOPT
    done ;;
  same100L)   # the same with the layout of stored descriptors and sub-cells (L), without and with the keys
    for K in L kbL kf15L; do
      run ky_h5000_single_dircd12k_h25_${K}_b512 --half 5000 --single --B 512 --order stable --strips 0 \
        --config configs/aerial/ky/c64_h25_f10n10_${K}.toml $DOPT
    done ;;
  ctl100)     # the not-in-map control of the same (reference h5000_single_nim_dircd12k_h25_b512)
    for K in kb kf12 kf15; do
      run ky_h5000_single_nim_dircd12k_h25_${K}_b512 --half 5000 --single --exclude-flight --B 512 --order stable \
        --strips 0 --config configs/aerial/ky/c64_h25_f10n10_${K}.toml $DOPT
    done ;;
  eval100)    # per-query CSVs, decision with the control, list coverage (count order and tail order)
    for K in kb kf12 kf15; do
      T=ky_h5000_single_dircd12k_h25_${K}_b512; R=ky-tune-B5km-single-dircd12k-h25-${K}
      $M scripts/aerial/pc_eval.py --tag $T --run $R
      $M scripts/aerial/pc_eval.py --tag ky_h5000_single_nim_dircd12k_h25_${K}_b512 --run ky-tune-B5km-single-nim-dircd12k-h25-${K}
      $M scripts/aerial/pc_decide.py --tag $T --control-tag ky_h5000_single_nim_dircd12k_h25_${K}_b512
      $M scripts/aerial/pc_lists.py $R-g512-s0
      $M scripts/aerial/pc_order.py --tags $T --B 512
    done ;;
  *) echo "unknown step $1"; exit 2 ;;
esac
