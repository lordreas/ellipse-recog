#!/usr/bin/env bash
# Part C (NCLT, BEVPlace++ global localisation) runs, one job at a time.
#   scripts/lidar_benchmarks/c_runs.sh dev     queries of 2012-05-26 and 2012-08-20 against 2012-01-15, and control
#   scripts/lidar_benchmarks/c_runs.sh test    queries of the six test sessions against 2012-01-15, and control
# METHODS="ours sc ..." limits the methods. GPU rows: shared lock (dev), exclusive lock (test, timing).
set -uo pipefail
here="$(cd "$(dirname "$0")" && pwd)"
phase="$1"
W=/home/leonard/git/ellipse-recog/data/work/demos/spires_baselines
if [ "$phase" = dev ]; then q="2012-05-26,2012-08-20"; gmode=shared
else q="2012-02-04,2012-03-17,2012-06-15,2012-09-28,2012-11-16,2013-02-23"; gmode=exclusive; fi
for m in ${METHODS:-ours sc bevplace egonn std btc}; do
  case "$m" in
    ours|ours_scanner|bevplace) mode=$gmode; envs=() ;;
    egonn) mode=$gmode; envs=(PY=$W/env/me_gpu/bin/python EGONN_DEVICE=cuda EGONN_GROUND=-0.1) ;;
    *) mode=cpu; envs=() ;;
  esac
  env "${envs[@]}" "$here/job.sh" "nclt_${m}_${phase}_own" "$mode" xs.py run --data nclt --method "$m" --qseqs "$q" | tail -n 1
  env "${envs[@]}" "$here/job.sh" "nclt_${m}_${phase}_control" "$mode" xs.py run --data nclt --method "$m" --qseqs "$q" --control | tail -n 1
done
echo "phase $phase done $(date)"
