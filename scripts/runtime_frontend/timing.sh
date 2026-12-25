#!/usr/bin/env bash
# Timing of the front-end, before (devel package) against after (this branch), one exclusive GPU lock per set (at
# most about 4 minutes each; docs/runtime_frontend.md):  timing.sh REF_SRC TAG [sets...]
#   REF_SRC: the src folder of an export of devel (git archive devel src)
set -u
B=$(cd "$(dirname "$0")/../.." && pwd)
M=/home/leonard/git/ellipse-recog
REF="$1"; tag="$2"; shift 2
export OMP_NUM_THREADS=3 OPENBLAS_NUM_THREADS=3 MKL_NUM_THREADS=3 B M REF tag
inner() {
  s="$1"
  echo "lock taken $(date +%T) set $s; load $(cut -d' ' -f1-3 /proc/loadavg)"
  nvidia-smi --query-gpu=utilization.gpu,memory.used --format=csv,noheader
  py() { "$M/scripts/tools/mem_run.sh" 8 env -u PYTHONPATH PYTHONPATH="$1" RTF_SRC="$1" "$M/.venv/bin/python" "${@:2}"; }
  py "$REF" "$B/scripts/runtime_frontend/chain_time.py" --set "$s" --tag "before_$tag"
  py "$B/src" "$B/scripts/runtime_frontend/chain_time.py" --set "$s" --tag "after_$tag"
  py "$REF" "$B/scripts/runtime_frontend/profile.py" --set "$s" --tag "xbefore_$tag" --reps 2
  py "$B/src" "$B/scripts/runtime_frontend/profile.py" --set "$s" --tag "xafter_$tag" --reps 2
  echo "lock released $(date +%T); load $(cut -d' ' -f1-3 /proc/loadavg)"
}
export -f inner
for s in "$@"; do
  "$M/scripts/tools/gpu_lock.sh" exclusive bash -c "inner $s"
done
