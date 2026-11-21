#!/usr/bin/env bash
# Load memory of maps (scripts/limits/load_mem.py), one process per load, through the 10 GB rule and the shared GPU
# lock; OLD_SRC=<folder with src/ of an older commit> measures that code ("before"); LOAD_ARGS: more arguments of
# load_mem.py (e.g. --no-layout).
#   scripts/limits/load_mem.sh <label> <config> <method> <map> [<map> ...]
set -u
root="$(cd "$(dirname "$0")/../.." && pwd)"
cd "$root"
export WORK_ROOT="${WORK_ROOT:-/home/leonard/git/ellipse-recog/data/work}"
export BOREAS_ROOT="${BOREAS_ROOT:-/home/leonard/git/ellipse-recog/data/boreas}"
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True OMP_NUM_THREADS=3
lock="${GPU_LOCK:-/home/leonard/git/ellipse-recog/scripts/tools/gpu_lock.sh}"
label="$1"; cfg="$2"; method="$3"; shift 3
L="$WORK_ROOT/demos/limits/logs"
mkdir -p "$L"
for map in "$@"; do
  log="$L/load-$label-$method-${map/:/-}.log"
  if [ -n "${OLD_SRC:-}" ]; then pp=(env PYTHONPATH="$OLD_SRC/src"); else pp=(env -u PYTHONPATH); fi
  /usr/bin/time -v nice -n 10 scripts/tools/mem_run.sh 10 "$lock" shared "${pp[@]}" uv run python \
    scripts/limits/load_mem.py --map "$map" --config "$cfg" --method "$method" --label "$label" ${LOAD_ARGS:-} > "$log" 2>&1
  echo "exit $? $label $method $map: $(grep '^{' "$log" | tail -1) $(grep -E 'Maximum resident' "$log")"
done
