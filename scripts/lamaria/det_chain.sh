#!/bin/bash
# Repeatability check of OKVIS2-X on R_01_easy (2.4 min of data): the main checkout's binary twice, this checkout's
# binary (log option off) once; each run under the shared lock and a memory limit.
HERE=$(cd "$(dirname "$0")" && pwd)
MAIN=${MAIN_CHECKOUT:-/home/leonard/git/ellipse-recog}
LOG=$MAIN/data/work/demos/lamaria/logs/det_check.log
MB=$MAIN/external/okvis2-x/build/minimal/okvis_app_export
WB=$(cd "$HERE/../.." && pwd)/external/okvis2-x/build/minimal/okvis_app_export
for job in "det_main1 $MB" "det_main2 $MB" "det_new1 $WB"; do
  set -- $job
  "$MAIN/scripts/tools/gpu_lock.sh" shared "$MAIN/scripts/tools/mem_run.sh" 10 "$HERE/det_check.sh" R_01_easy "$1" "$2" >> "$LOG" 2>&1
done
for b in det_main2 det_new1; do
  "$HERE/py.sh" "$HERE/same_traj.py" R_01_easy det_main1 "$b" >> "$LOG" 2>&1
done
echo "det chain end" >> "$LOG"
