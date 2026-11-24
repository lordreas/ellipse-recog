#!/usr/bin/env bash
# Look ahead on the TUNE part (lead's order of 2026-11-24), after the given process ends; each run is evaluated on the
# processor while the next one runs on the GPU (calibration: the 100 km2 control at the same tolerance,
# scripts/aerial/pc_calib_tol.sh):
# D5b strips at 3 m, 625 km2; D5c single images at 2.5 m, 2,460 km2; D5d strips at 3 m, 2,460 km2.
#   bash scripts/aerial/pc_chain_ahead.sh [pid to wait for]
set -uo pipefail
cd "$(dirname "$0")/../.."
export BOREAS_ROOT=${BOREAS_ROOT:-/home/leonard/git/ellipse-recog/data/boreas}
export WORK_ROOT=${WORK_ROOT:-/home/leonard/git/ellipse-recog/data/work}
[ $# -ge 1 ] && tail --pid="$1" -f /dev/null
LOCK=/home/leonard/git/ellipse-recog/scripts/tools/gpu_lock.sh
L=$WORK_ROOT/demos/aerial/pieces_logs
PY="env -u PYTHONPATH OMP_NUM_THREADS=8 nice -n 10 uv run python"
DOPT="--map-dir harris05_d5k_ow4 --qvariant d_harris05_d5k_ow4_z19 --count-variant d_harris05_d12k_ow4_z19 --piece-dirs"
C0=configs/aerial/ft/c64_h25_f10n10.toml
C3=configs/aerial/ft/c64_q4k_h30_f10n10.toml
run() {
  local tag=$1; shift
  $LOCK shared scripts/tools/mem_run.sh 10 $PY scripts/aerial/pc_run.py --tag "$tag" "$@" >> "$L/$tag.log" 2>&1 \
    || echo "FAILED $tag"
}
evaluate() {   # tag, run id, calibration
  CAL=$3 bash scripts/aerial/pc_evaluate.sh "$1" "$2" >> "$L/eval_$1.log" 2>&1
  echo "evaluated $1 $(date +%T)" >> "$L/ahead.log"
}
run h12500_p5_dircd12kq4k_h30_b512 --half 12500 --size 5000 --B 512 --order stable --strips 3 --config $C3 $DOPT
echo "D5b run done $(date +%T)" >> "$L/ahead.log"
evaluate h12500_p5_dircd12kq4k_h30_b512 pc-tune-B12.5km-P5-dircd12kq4k-h30 pc-decide-h5000_single_dircd12kq4k_h30_b512 &
run h24800_p5o200_dircd12k_h25_b512 --half 24800 --size 5000 --overlap 200 --B 512 --order stable --strips 0 --config $C0 $DOPT
echo "D5c run done $(date +%T)" >> "$L/ahead.log"
evaluate h24800_p5o200_dircd12k_h25_b512 pc-tune-B24.8km-P5o200-dircd12k-h25 pc-decide-h5000_single_dircd12k_h25_b512 &
run h24800_p5o200_dircd12kq4k_h30_b512 --half 24800 --size 5000 --overlap 200 --B 512 --order stable --strips 3 --config $C3 $DOPT
echo "D5d run done $(date +%T)" >> "$L/ahead.log"
evaluate h24800_p5o200_dircd12kq4k_h30_b512 pc-tune-B24.8km-P5o200-dircd12kq4k-h30 pc-decide-h5000_single_dircd12kq4k_h30_b512
wait
