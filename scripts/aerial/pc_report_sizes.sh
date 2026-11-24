#!/usr/bin/env bash
# REPORT PART of the piece method for chosen map sizes (the steps of scripts/aerial/pc_report.sh, one size at a time).
# RUN ONLY WITH THE LEAD'S GO.
#   bash scripts/aerial/pc_report_sizes.sh second 3 "100 625"     # strips of 7, 100 and 625 km2
#   bash scripts/aerial/pc_report_sizes.sh second 3 2460          # strips of 7, 2,460 km2
#   bash scripts/aerial/pc_report_sizes.sh v2 0 "100 625 2460"    # variant 2: single images at 2.5 m
set -uo pipefail
cd "$(dirname "$0")/../.."
export BOREAS_ROOT=${BOREAS_ROOT:-/home/leonard/git/ellipse-recog/data/boreas}
export WORK_ROOT=${WORK_ROOT:-/home/leonard/git/ellipse-recog/data/work}
V=${1:?first or second}
S=${2:?0 (single images) or 3 (strips of 7)}
SIZES=${3:-"100 625 2460"}
LOCK=/home/leonard/git/ellipse-recog/scripts/tools/gpu_lock.sh
L=$WORK_ROOT/demos/aerial/pieces_logs
PY="env -u PYTHONPATH OMP_NUM_THREADS=8 nice -n 10 uv run python"
EV="scripts/tools/mem_run.sh 10 env -u PYTHONPATH uv run python scripts/aerial/pc_eval.py"
DOPT="--map-dir harris05_d5k_ow4 --qvariant d_harris05_d5k_ow4_z19"
if [ "$V" = second ]; then
  DOPT="$DOPT --count-variant d_harris05_d12k_ow4_z19"
  if [ "$S" = 0 ]; then C=configs/aerial/ft/c64_f10n10.toml; N=dircd12k; else C=configs/aerial/ft/c64_q4k_f10n10.toml; N=dircd12kq4k; fi
elif [ "$V" = v2 ]; then          # variant 2 (lead, 2026-11-24): single images at lookup tolerance 2.5 m
  DOPT="$DOPT --count-variant d_harris05_d12k_ow4_z19"
  if [ "$S" = 0 ]; then C=configs/aerial/ft/c64_h25_f10n10.toml; N=dircd12k-h25; else C=configs/aerial/ft/c64_q4k_f10n10.toml; N=dircd12kq4k; fi
elif [ "$V" = first ]; then
  C=configs/aerial/ft/c64_f10n10.toml; N=dir
else
  echo "variant: first or second"; exit 2
fi
run() {
  local tag=$1; shift
  $LOCK shared scripts/tools/mem_run.sh 10 $PY scripts/aerial/pc_run.py --part report --tag "$tag" "$@" >> "$L/$tag.log" 2>&1 \
    || echo "FAILED $tag"
}
ev() {
  local tag=$1 rid=$2; shift 2
  $EV --tag "$tag" --run "$rid" "$@"
  $EV --tag "$tag" --run "$rid" --B 512 --nhyp 1000 --only-hyp "$@"
}
COMMON="--B 512 --order stable --strips $S --config $C $DOPT"
for A in $SIZES; do
  case $A in
    100)
      run rep_h5000_single_$N-s$S --half 5000 --single $COMMON
      run rep_h5000_single_nim_$N-s$S --half 5000 --single --exclude-flight $COMMON
      ev rep_h5000_single_$N-s$S pc-report-B5km-single-$N
      ev rep_h5000_single_nim_$N-s$S pc-report-B5km-single-$N-nimmap ;;
    625)
      run rep_h12500_p5_$N-s$S --half 12500 --size 5000 --piece-dirs $COMMON
      ev rep_h12500_p5_$N-s$S pc-report-B12.5km-P5-$N
      ev rep_h12500_p5_$N-s$S pc-report-B12.5km-P5-$N --drop-flight ;;
    2460)
      run rep_h24800_p5o200_$N-s$S --half 24800 --size 5000 --overlap 200 --piece-dirs $COMMON
      ev rep_h24800_p5o200_$N-s$S pc-report-B24.8km-P5o200-$N
      ev rep_h24800_p5o200_$N-s$S pc-report-B24.8km-P5o200-$N --drop-flight ;;
  esac
  echo "REPORT $V s$S $A km2 done $(date +%T)"
done
