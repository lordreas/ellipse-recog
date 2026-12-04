#!/usr/bin/env bash
# Unified method U on the development sets of KITTI and MulRan (docs/unified_method.md); METHODS="ours_u ours_uo".
cd "$(dirname "$0")"
export CORES=0-3 OMP_NUM_THREADS=4
for m in ${METHODS:-ours_u ours_uo}; do
  for s in 07 09 13 15 16 18 03 04 10; do
    ./job.sh "u_kitti_${m}_${s}_lc" shared lc.py run --data kitti --seq "$s" --method "$m" | tail -n 1
    ./job.sh "u_kitti_${m}_${s}_control" shared lc.py run --data kitti --seq "$s" --method "$m" --kind control | tail -n 1
  done
  ./job.sh "u_mulran_${m}_Riverside03_lc" shared lc.py run --data mulran --seq Riverside03 --method "$m" | tail -n 1
  ./job.sh "u_mulran_${m}_xs" shared xs.py run --data mulran --method "$m" --map Riverside01 --qseqs Riverside03 | tail -n 1
  ./job.sh "u_mulran_${m}_control" shared xs.py run --data mulran --method "$m" --qseqs Riverside03 --control | tail -n 1
done
echo u_runs done
