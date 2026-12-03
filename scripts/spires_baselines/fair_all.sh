#!/usr/bin/env bash
# 2026-12-03, one job at a time, at most 6 cores:
#   fair_all.sh spread   three identical runs of the frozen KISS-Matcher C++ row (validation, submaps, own and control)
#   fair_all.sh fair     fair test on Bodleian Library 02 with the frozen round-2 rows: own map, the three development
#                        maps (control), and the development tuning queries against the Bodleian map (control)
set -uo pipefail
here="$(cd "$(dirname "$0")" && pwd)"
W=/home/leonard/git/ellipse-recog/data/work/demos/spires_baselines
J="$here/job.sh"
export CORES=0-5 OMP_NUM_THREADS=4 NATIVE_BEST_STD=g22
if [ "$1" = spread ]; then
  for r in 1 2 3; do
    "$J" spread_kiss_own_r$r cpu run.py --method kiss_cpp --split val --cloud sub --rep $r | tail -n 1
    "$J" spread_kiss_ctl_r$r cpu run.py --method kiss_cpp --split val --cloud sub --control --rep $r | tail -n 1
  done
  exit 0
fi
for m in sc bevplace bevplace_ft egonn egonn_ft std@s3 btc@g03 kiss_cpp; do
  case "$m" in
    bevplace|bevplace_ft) mode=shared; envs=() ;;
    egonn) mode=shared; envs=(PY=$W/env/me_gpu/bin/python EGONN_DEVICE=cuda) ;;
    egonn_ft) mode=shared; envs=(PY=$W/env/me_gpu/bin/python EGONN_DEVICE=cuda EGONN_WEIGHTS=$W/egonn_ft/model_best.pth) ;;
    *) mode=cpu; envs=() ;;
  esac
  for c in sub scan; do
    for ms in bodleian-library christ-church keble-college observatory-quarter; do
      env "${envs[@]}" "$J" "fair_${m}_${c}_${ms}" "$mode" run.py --method "$m" --split fair --cloud "$c" --map-site "$ms" | tail -n 1
    done
    env "${envs[@]}" "$J" "fair_${m}_${c}_tune_vs_bod" "$mode" run.py --method "$m" --split tune --cloud "$c" \
      --map-site bodleian-library | tail -n 1
  done
done
echo "fair done $(date)"
