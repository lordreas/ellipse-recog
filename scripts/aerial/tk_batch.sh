#!/usr/bin/env bash
# A batch of k-tuple runs (brief "tuples"; tune part only), each run evaluated on the processor while the next one
# runs on the GPU.
#   bash scripts/aerial/tk_batch.sh <map: 100|625|2460> <form> [<form> ...]
# 100 km2: the single map and its control map (flight area removed); 625 km2: 25 pieces; 2,460 km2: 100 pieces with
# 200 m overlap (controls by omission). Run ids tk-tune-<map>-<form>; tags tk_<map>_<form>.
set -uo pipefail
cd "$(dirname "$0")/../.."
export WORK_ROOT=${WORK_ROOT:-/home/leonard/git/ellipse-recog/data/work}
L=$WORK_ROOT/demos/aerial/tk_logs
mkdir -p "$L"
MAP=$1; shift
EXTRA=${EXTRA:-}
for F in "$@"; do
  N=${F//./p}
  case $MAP in
    100)
      T=tk_h5000_single_$N; C=tk_h5000_single_nim_$N; R=tk-tune-B5km-single-$F
      bash scripts/aerial/tk_job.sh "$T" --form "$F" --half 5000 --single $EXTRA
      bash scripts/aerial/tk_job.sh "$C" --form "$F" --half 5000 --single --exclude-flight $EXTRA
      bash scripts/aerial/tk_eval.sh "$T" "$R" "$C" >> "$L/eval_$T.log" 2>&1 &
      ;;
    625)
      T=tk_h12500_p5_$N; R=tk-tune-B12.5km-P5-$F
      bash scripts/aerial/tk_job.sh "$T" --form "$F" --half 12500 $EXTRA
      bash scripts/aerial/tk_eval.sh "$T" "$R" >> "$L/eval_$T.log" 2>&1 &
      ;;
    2460)
      T=tk_h24800_p5o200_$N; R=tk-tune-B24.8km-P5o200-$F
      bash scripts/aerial/tk_job.sh "$T" --form "$F" --half 24800 --overlap 200 $EXTRA
      bash scripts/aerial/tk_eval.sh "$T" "$R" >> "$L/eval_$T.log" 2>&1 &
      ;;
    *) echo "map 100, 625 or 2460"; exit 2 ;;
  esac
  echo "$(date +%T) run done $MAP $F" >> "$L/batch.log"
done
wait
echo "$(date +%T) batch done $MAP $*" >> "$L/batch.log"
