#!/usr/bin/env bash
# Part A (KITTI loop closure) runs, one job at a time.
#   scripts/lidar_benchmarks/a_runs.sh dev     loop closure of 07 09 13 15 16 18 03 04 10 and control of 07-18 (main rule)
#   scripts/lidar_benchmarks/a_runs.sh test    loop closure (main and paper rules) and control of 00 02 05 06 08
# METHODS="ours sc ..." limits the methods. GPU rows: shared lock (dev), exclusive lock (test, timing).
set -uo pipefail
here="$(cd "$(dirname "$0")" && pwd)"
phase="$1"
W=/home/leonard/git/ellipse-recog/data/work/demos/spires_baselines
if [ "$phase" = dev ]; then lcs="07 09 13 15 16 18 03 04 10"; ctls="07 09 13 15 16 18"; gmode=shared
else lcs="00 02 05 06 08"; ctls="$lcs"; gmode=exclusive; fi
for m in ${METHODS:-ours sc bevplace egonn std btc}; do
  case "$m" in
    ours|bevplace) mode=$gmode; envs=() ;;
    egonn) mode=$gmode; envs=(PY=$W/env/me_gpu/bin/python EGONN_DEVICE=cuda EGONN_GROUND=-1.5) ;;
    *) mode=cpu; envs=() ;;
  esac
  rules=main
  if [ "$phase" = test ]; then case "$m" in sc|std|btc) rules="main paper" ;; esac; fi
  for s in $lcs; do
    for r in $rules; do
      env "${envs[@]}" "$here/job.sh" "kitti_${m}_${s}_lc_${r}" "$mode" lc.py run --seq "$s" --method "$m" --rule "$r" | tail -n 1
    done
  done
  for s in $ctls; do
    env "${envs[@]}" "$here/job.sh" "kitti_${m}_${s}_control" "$mode" lc.py run --seq "$s" --method "$m" --kind control | tail -n 1
  done
done
echo "phase $phase done $(date)"
