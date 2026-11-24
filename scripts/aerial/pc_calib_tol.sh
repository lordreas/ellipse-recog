#!/usr/bin/env bash
# Calibration maps for the wider lookup tolerances (tune part only): the single 100 km2 map and its not-in-map control
# (flight area removed) with single images at 2.5 m (c64_h25_f10n10) and strips at 3 m (c64_q4k_h30_f10n10), dense
# count, 512 bins; then the decision study with that control (the thresholds of the scaled bound at that tolerance).
#   bash scripts/aerial/pc_calib_tol.sh
set -uo pipefail
cd "$(dirname "$0")/../.."
export BOREAS_ROOT=${BOREAS_ROOT:-/home/leonard/git/ellipse-recog/data/boreas}
export WORK_ROOT=${WORK_ROOT:-/home/leonard/git/ellipse-recog/data/work}
LOCK=/home/leonard/git/ellipse-recog/scripts/tools/gpu_lock.sh
L=$WORK_ROOT/demos/aerial/pieces_logs
PY="env -u PYTHONPATH OMP_NUM_THREADS=8 nice -n 10 uv run python"
M="scripts/tools/mem_run.sh 10 env -u PYTHONPATH uv run python"
DOPT="--map-dir harris05_d5k_ow4 --qvariant d_harris05_d5k_ow4_z19 --count-variant d_harris05_d12k_ow4_z19"
run() {
  local tag=$1; shift
  $LOCK shared scripts/tools/mem_run.sh 10 $PY scripts/aerial/pc_run.py --tag "$tag" "$@" >> "$L/$tag.log" 2>&1 \
    || echo "FAILED $tag"
}
for S in 0 3; do
  if [ $S = 0 ]; then C=configs/aerial/ft/c64_h25_f10n10.toml; N=dircd12k_h25; else C=configs/aerial/ft/c64_q4k_h30_f10n10.toml; N=dircd12kq4k_h30; fi
  run h5000_single_${N}_b512 --half 5000 --single --B 512 --order stable --strips $S --config $C $DOPT
  run h5000_single_nim_${N}_b512 --half 5000 --single --exclude-flight --B 512 --order stable --strips $S --config $C $DOPT
  $M scripts/aerial/pc_eval.py --tag h5000_single_${N}_b512 --run pc-tune-B5km-single-$N
  $M scripts/aerial/pc_decide.py --tag h5000_single_${N}_b512 --control-tag h5000_single_nim_${N}_b512
done
