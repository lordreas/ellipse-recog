#!/usr/bin/env bash
# Odometry time at 3 threads (the setting of the final design): each variant alone, first 1000 scans of the
# development drive 2024-12-04-14-34.   odo_time.sh V1 V2 ...
set -u
W="$(cd "$(dirname "$0")/../.." && pwd)"
M=/home/leonard/git/ellipse-recog
R=/media/leonard/T9/ellipse-recog/runtime_engine
export ODO_THREADS=3 OMP_NUM_THREADS=3 OPENBLAS_NUM_THREADS=3 MKL_NUM_THREADS=3
for v in "$@"; do
  echo "$v start $(date +%T); load $(cut -d' ' -f1-3 /proc/loadavg)"
  "$M/scripts/tools/mem_run.sh" 2.5 env -u PYTHONPATH PYTHONPATH="$W/src" RTE_OUT="$R/odo_time" "$M/.venv/bin/python" \
    "$W/scripts/runtime_engine/odo_var.py" run rt 2024-12-04-14-34 --n 1000 --variants "$v" | grep '^{'
done
echo ODO TIME DONE
