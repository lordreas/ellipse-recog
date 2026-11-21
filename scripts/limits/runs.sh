#!/usr/bin/env bash
# Runs of docs/scale_limits.md through the common runner (no refine, shared GPU lock, 10 GB RAM each), one after the
# other:
#   scripts/limits/runs.sh <set>:<run-id>:<config>:<method>[,<method>...] ...
# <set>: gs-validation, gs-test or fw (all five freeway sets; the config decides the map). <config>: a file under
# configs/ (e.g. boreas/kernels_gs.toml, limits/limits_gs.toml). Logs: $WORK_ROOT/demos/limits/logs/<run-id>.log
# GPU_LOCK: the lock script of the main checkout (one lock file for every worktree). SRC: a folder with a copy of
# src/ (e.g. git archive HEAD src) that the runs import instead of the worktree's sources (edits do not reach them).
set -u
root="$(cd "$(dirname "$0")/../.." && pwd)"
cd "$root"
export WORK_ROOT="${WORK_ROOT:-/home/leonard/git/ellipse-recog/data/work}"
export BOREAS_ROOT="${BOREAS_ROOT:-/home/leonard/git/ellipse-recog/data/boreas}"
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True OMP_NUM_THREADS=3
lock="${GPU_LOCK:-/home/leonard/git/ellipse-recog/scripts/tools/gpu_lock.sh}"
L="$WORK_ROOT/demos/limits/logs"
mkdir -p "$L"
for a in "$@"; do
  IFS=: read -r set id cfg ms <<< "$a"
  case "$set" in
    gs-validation) args="--split validation" ;;
    gs-test) args="--split test" ;;
    fw) args="" ;;
    *) echo "unknown set $set"; continue ;;
  esac
  echo "$id start $(date +%T) load $(cut -d' ' -f1 /proc/loadavg)"
  if [ -n "${SRC:-}" ]; then pp=(env PYTHONPATH="$SRC/src"); else pp=(env -u PYTHONPATH); fi
  /usr/bin/time -v nice -n 10 scripts/tools/mem_run.sh 10 "$lock" shared "${pp[@]}" uv run python \
    -m ellipse_recog.eval.run --config "configs/$cfg" $args --methods ${ms//,/ } --no-refine --run-id "$id" \
    > "$L/$id.log" 2>&1
  echo "$id exit $? $(date +%T) load $(cut -d' ' -f1 /proc/loadavg) $(grep 'Maximum resident' "$L/$id.log")"
done
