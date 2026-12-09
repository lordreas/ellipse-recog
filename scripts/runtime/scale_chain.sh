#!/usr/bin/env bash
# Full chain of the final design at map size (docs/runtime_cuda.md section 11): one exclusive GPU lock request per
# query set and step, both table forms (no stored descriptors, f32) in it, one process each.
#   scripts/runtime/scale_chain.sh [sets] [steps] [tag]      defaults: t_kitti00 t_dcc02 t_nclt0204 / own j316 j1000
# Logs: <main>/data/work/demos/runtime/logs/sc_<set>_<step>.log
set -uo pipefail
here="$(cd "$(dirname "$0")/../.." && pwd)"
main="${MAIN_CHECKOUT:-/home/leonard/git/ellipse-recog}"
sets="${1:-t_kitti00 t_dcc02 t_nclt0204}"; steps="${2:-own j316 j1000}"; tag="${3:-}"
logs="$main/data/work/demos/runtime/logs"
mkdir -p "$logs"
cd "$here"
export WORK_ROOT="$main/data/work"
for q in $sets; do
  for st in $steps; do
    "$main/scripts/tools/gpu_lock.sh" exclusive "$main/scripts/tools/mem_run.sh" 10 env -u PYTHONPATH OMP_NUM_THREADS=4 \
      bash -c "for f in none f32; do uv run python -u scripts/runtime/scale_chain.py --qset $q --step $st --form \$f --tag '$tag'; done" \
      > "$logs/sc_${q}_$st$tag.log" 2>&1
    echo "$q $st: exit $?; $(tail -n 1 "$logs/sc_${q}_$st$tag.log" | cut -c1-200)"
  done
done
