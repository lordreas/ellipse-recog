#!/usr/bin/env bash
# REPORT PART (203 queries) of the piece method. RUN ONLY WITH THE LEAD'S GO (rules: one run per final variant).
#   bash scripts/aerial/pc_report.sh second     # dense count set; single images c64_f10n10, strips c64_q4k_f10n10
#   bash scripts/aerial/pc_report.sh first      # direction filter and count (c64_f10n10) for both
# Per map size: 100 km2 as one piece (control: the map without the flight area, a second run), 625 km2 in 25 pieces,
# 2,460 km2 in 100 pieces with 200 m overlap (control: the flight pieces left out of the same run). 512 bins per piece;
# per-query CSVs for 8, 32, 128, 512 bins (today's rule) and hypothesis lists of 100 and 1,000 (normal and control).
# Run ids: pc-report-<B5km-single|B12.5km-P5|B24.8km-P5o200>-<variant>-g<B>-s<0|3>[-nim]; lists
# results/pc-hyp[1000]-<run id>.npz.
set -uo pipefail
cd "$(dirname "$0")/../.."
export BOREAS_ROOT=${BOREAS_ROOT:-/home/leonard/git/ellipse-recog/data/boreas}
export WORK_ROOT=${WORK_ROOT:-/home/leonard/git/ellipse-recog/data/work}
V=${1:?first or second}
LOCK=/home/leonard/git/ellipse-recog/scripts/tools/gpu_lock.sh
L=$WORK_ROOT/demos/aerial/pieces_logs
PY="env -u PYTHONPATH OMP_NUM_THREADS=8 nice -n 10 uv run python"
EV="scripts/tools/mem_run.sh 10 env -u PYTHONPATH uv run python scripts/aerial/pc_eval.py"
DOPT="--map-dir harris05_d5k_ow4 --qvariant d_harris05_d5k_ow4_z19"
if [ "$V" = second ]; then
  C0="configs/aerial/ft/c64_f10n10.toml"; C3="configs/aerial/ft/c64_q4k_f10n10.toml"
  DOPT="$DOPT --count-variant d_harris05_d12k_ow4_z19"; N0=dircd12k; N3=dircd12kq4k
elif [ "$V" = first ]; then
  C0="configs/aerial/ft/c64_f10n10.toml"; C3=$C0; N0=dir; N3=dir
else
  echo "variant: first or second"; exit 2
fi
run() {
  local tag=$1; shift
  $LOCK shared scripts/tools/mem_run.sh 10 $PY scripts/aerial/pc_run.py --part report --tag "$tag" "$@" >> "$L/$tag.log" 2>&1 \
    || echo "FAILED $tag"
}
ev() {      # tag, run id, extra arguments
  local tag=$1 rid=$2; shift 2
  $EV --tag "$tag" --run "$rid" "$@"
  $EV --tag "$tag" --run "$rid" --B 512 --nhyp 1000 --only-hyp "$@"
}
for S in 0 3; do
  if [ $S = 0 ]; then C=$C0; N=$N0; else C=$C3; N=$N3; fi
  run rep_h5000_single_$N-s$S --half 5000 --single --B 512 --order stable --strips $S --config $C $DOPT
  run rep_h5000_single_nim_$N-s$S --half 5000 --single --exclude-flight --B 512 --order stable --strips $S --config $C $DOPT
  run rep_h12500_p5_$N-s$S --half 12500 --size 5000 --B 512 --order stable --strips $S --config $C $DOPT --piece-dirs
  run rep_h24800_p5o200_$N-s$S --half 24800 --size 5000 --overlap 200 --B 512 --order stable --strips $S --config $C $DOPT --piece-dirs
  ev rep_h5000_single_$N-s$S pc-report-B5km-single-$N
  ev rep_h5000_single_nim_$N-s$S pc-report-B5km-single-$N-nimmap
  ev rep_h12500_p5_$N-s$S pc-report-B12.5km-P5-$N
  ev rep_h12500_p5_$N-s$S pc-report-B12.5km-P5-$N --drop-flight
  ev rep_h24800_p5o200_$N-s$S pc-report-B24.8km-P5o200-$N
  ev rep_h24800_p5o200_$N-s$S pc-report-B24.8km-P5o200-$N --drop-flight
done
