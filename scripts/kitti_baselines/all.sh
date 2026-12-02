#!/usr/bin/env bash
# All runs of one phase, one job at a time (never more than 8 threads of ours on the machine).
#   scripts/kitti_baselines/all.sh dev     development: own and control of 07 09 13 15 16 18, negatives 03 04 10
#   scripts/kitti_baselines/all.sh test    test: own and control of 00 02 05 06 08 (GPU rows under the exclusive lock)
# METHODS="ours sc ..." limits the methods.
set -uo pipefail
here="$(cd "$(dirname "$0")" && pwd)"
phase="$1"
W=/home/leonard/git/ellipse-recog/data/work/demos/spires_baselines
if [ "$phase" = dev ]; then seqs="07 09 13 15 16 18"; gmode=shared; else seqs="00 02 05 06 08"; gmode=exclusive; fi
K="$here/kchain.sh"
for m in ${METHODS:-ours sc bevplace egonn std btc kiss_cpp}; do
  case "$m" in
    ours|bevplace) mode=$gmode; envs=() ;;
    egonn) mode=$gmode; envs=(PY=$W/env/me_gpu/bin/python EGONN_DEVICE=cuda EGONN_GROUND=-1.5) ;;
    kiss_cpp) mode=cpu; envs=(CORES=0-7 OMP_NUM_THREADS=8 STEP=5) ;;
    *) mode=cpu; envs=() ;;
  esac
  for kind in own control; do env "${envs[@]}" "$K" "$mode" "$m" "$kind" $seqs; done
  if [ "$phase" = dev ]; then env "${envs[@]}" "$K" "$mode" "$m" neg 03 04 10; fi
done
echo "phase $phase done $(date)"
