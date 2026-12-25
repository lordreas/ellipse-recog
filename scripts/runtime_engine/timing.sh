#!/usr/bin/env bash
# Timing of the engine and the decision (docs/runtime_engine.md): one exclusive GPU lock per call (at most about
# 4 minutes): the given sets, single scan and accumulated query, 300 queries, 3 timed runs each.
#   timing.sh TREE TAG SETS...      TREE = a code tree with scripts/runtime_engine/engine_prof.py and src/
set -u
OPTS="${OPTS:-}"
T="$1"; tag="$2"; shift 2; SETS="$*"
M=/home/leonard/git/ellipse-recog
export OMP_NUM_THREADS=3 OPENBLAS_NUM_THREADS=3 MKL_NUM_THREADS=3
py() { "$M/scripts/tools/mem_run.sh" 7 env -u PYTHONPATH PYTHONPATH="$T/src" "$M/.venv/bin/python" "$T/scripts/runtime_engine/engine_prof.py" "$@"; }
inner() {
  echo "lock taken $(date +%T); load $(cut -d' ' -f1-3 /proc/loadavg)"; nvidia-smi --query-gpu=utilization.gpu,memory.used --format=csv,noheader
  for s in $SETS; do py time --set "$s" --tag "$tag" ${OPTS:+--opts $OPTS}; py time --set "$s" --acc --tag "$tag" ${OPTS:+--opts $OPTS}; done
  echo "lock released $(date +%T); load $(cut -d' ' -f1-3 /proc/loadavg)"
}
export -f inner py; export T tag M SETS OPTS
"$M/scripts/tools/gpu_lock.sh" exclusive bash -c inner
