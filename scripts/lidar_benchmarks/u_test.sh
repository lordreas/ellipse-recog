#!/usr/bin/env bash
# Test runs of U (docs/unified_method.md, frozen pairs of commit ae95d6d; second variant of ours on these test sets):
# single view (ours_u) and accumulation (ours_ua). Each run once; exclusive GPU lock (times reported).
cd "$(dirname "$0")"
export CORES=${CORES:-0-5} OMP_NUM_THREADS=4
j() { ./job.sh "$1" exclusive "${@:2}" | tail -n 1; }
for m in ${METHODS:-ours_u ours_ua}; do
  for s in 00 02 05 06 08; do
    j "ut_k1_${m}_${s}_own" ../kitti_baselines/run_kitti.py --method "$m" --seq "$s" --kind own
    j "ut_k1_${m}_${s}_control" ../kitti_baselines/run_kitti.py --method "$m" --seq "$s" --kind control
    j "ut_klc_${m}_${s}" lc.py run --data kitti --seq "$s" --method "$m"
    j "ut_klc_${m}_${s}_control" lc.py run --data kitti --seq "$s" --method "$m" --kind control
  done
  for s in KAIST01 KAIST02 KAIST03 DCC03 Riverside02; do
    j "ut_mlc_${m}_${s}" lc.py run --data mulran --seq "$s" --method "$m"
  done
  j "ut_mxs_${m}_DCC" xs.py run --data mulran --method "$m" --map DCC01 --qseqs DCC02
  j "ut_mxs_${m}_Riverside" xs.py run --data mulran --method "$m" --map Riverside01 --qseqs Riverside02
  for q in KAIST01,KAIST02,KAIST03 DCC02,DCC03 Riverside02; do
    j "ut_mctl_${m}_${q//,/_}" xs.py run --data mulran --method "$m" --qseqs "$q" --control
  done
  q=2012-02-04,2012-03-17,2012-06-15,2012-09-28,2012-11-16,2013-02-23
  j "ut_nclt_${m}_own" xs.py run --data nclt --method "$m" --qseqs "$q"
  j "ut_nclt_${m}_control" xs.py run --data nclt --method "$m" --qseqs "$q" --control
done
echo u_test done
