#!/usr/bin/env bash
# Forms on the 100 km2 single map without a control run (the equal-candidates path of the lead, 2026-11-24 23:00):
# list coverage against voting candidates. Tune part only.
#   bash scripts/aerial/tk_path.sh <form> [<form> ...]
set -uo pipefail
cd "$(dirname "$0")/../.."
export WORK_ROOT=${WORK_ROOT:-/home/leonard/git/ellipse-recog/data/work}
L=$WORK_ROOT/demos/aerial/tk_logs
for F in "$@"; do
  N=${F//./p}
  T=tk_h5000_single_$N; R=tk-tune-B5km-single-$F
  bash scripts/aerial/tk_job.sh "$T" --form "$F" --half 5000 --single
  bash scripts/aerial/tk_eval.sh "$T" "$R" none >> "$L/eval_$T.log" 2>&1 &
  echo "$(date +%T) path run done $F" >> "$L/batch.log"
done
wait
