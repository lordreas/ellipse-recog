#!/usr/bin/env bash
# Second run of the dense check (docs/proof/dense_check.md sections 8-9): window query cloud of the accumulated
# answers, held-out sample, held-out false answers. Two streams (car sets on the NAS, Road Trip on the T9), 2 threads
# each, under the memory limit of scripts/tools/mem_run.sh. Log: <OUT>/run2.log, end marker "END dense_check2".
set -u
cd "$(dirname "$0")/../.."
OUT=/media/leonard/T9/ellipse-recog/dense_check
LOG=$OUT/run2.log
py() { scripts/tools/mem_run.sh 8 env -u PYTHONPATH uv run python scripts/proof/dense_check.py "$@"; }
{
  echo "START $(date '+%F %T')"
  ( py window --part car; py odo; py heldout --part car; echo "car stream end $(date '+%F %T')" ) > "$OUT/run2_car.log" 2>&1 &
  ( py window --part rt; py hard; py heldout --part rt; echo "rt stream end $(date '+%F %T')" ) > "$OUT/run2_rt.log" 2>&1 &
  wait
  tail -n 3 "$OUT/run2_car.log" "$OUT/run2_rt.log"
  py table2 > "$OUT/table2.txt" 2>&1
  echo "table2 exit $?"
  echo "END dense_check2 $(date '+%F %T')"
} >> "$LOG" 2>&1
