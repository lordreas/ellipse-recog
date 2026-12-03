#!/usr/bin/env bash
# Part B (MulRan) runs, one job at a time.
#   scripts/lidar_benchmarks/b_runs.sh dev    loop closure of Riverside03, Riverside01 -> 03, control of Riverside03
#   scripts/lidar_benchmarks/b_runs.sh test   loop closure of KAIST01-03, DCC03, Riverside02; DCC01 -> 02 and
#                                             Riverside01 -> 02; control of every test query sequence
# METHODS="ours sc ..." limits the methods; kiss_cpp: multi-session only, every 10th query, 32 GB, alone.
set -uo pipefail
here="$(cd "$(dirname "$0")" && pwd)"
phase="$1"
W=/home/leonard/git/ellipse-recog/data/work/demos/spires_baselines
if [ "$phase" = dev ]; then lcs="Riverside03"; xs="Riverside01:Riverside03"; ctls="Riverside03"; gmode=shared
else lcs="KAIST01 KAIST02 KAIST03 DCC03 Riverside02"; xs="DCC01:DCC02 Riverside01:Riverside02"
  ctls="KAIST01,KAIST02,KAIST03 DCC02,DCC03 Riverside02"; gmode=exclusive; fi
for m in ${METHODS:-ours sc bevplace egonn std btc kiss_cpp}; do
  case "$m" in
    ours|bevplace) mode=$gmode; envs=() ;;
    egonn) mode=$gmode; envs=(PY=$W/env/me_gpu/bin/python EGONN_DEVICE=cuda) ;;      # EgoNN's MulRan ground cut
    kiss_cpp) mode=cpu; envs=(MEM_GB=32 OMP_NUM_THREADS=6) ;;
    *) mode=cpu; envs=() ;;
  esac
  if [ "$m" != kiss_cpp ]; then
    for s in $lcs; do
      env "${envs[@]}" "$here/job.sh" "mulran_${m}_${s}_lc" "$mode" lc.py run --data mulran --seq "$s" --method "$m" | tail -n 1
    done
  fi
  for p in $xs; do
    env "${envs[@]}" "$here/job.sh" "mulran_${m}_${p/:/_}_xs" "$mode" xs.py run --data mulran --method "$m" --map "${p%%:*}" --qseqs "${p##*:}" | tail -n 1
  done
  for q in $ctls; do
    env "${envs[@]}" "$here/job.sh" "mulran_${m}_${q//,/_}_control" "$mode" xs.py run --data mulran --method "$m" --qseqs "$q" --control | tail -n 1
  done
done
echo "phase $phase done $(date)"
