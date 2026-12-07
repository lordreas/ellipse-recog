#!/usr/bin/env bash
# Rule A for the sub-cell designs (docs/scale_lookup.md section 11): own-map statistics with the design itself, and the
# missing steps 10 and 30 km of the sub-cell runs (development query sets only).
set -uo pipefail
here="$(cd "$(dirname "$0")" && pwd)"
repo="$(cd "$here/../.." && pwd)"
main="${MAIN_CHECKOUT:-/home/leonard/git/ellipse-recog}"
export WORK_ROOT="$main/data/work"
logs="$main/data/work/demos/scale_lookup/logs"
cd "$repo"
run() {   # log name, bench arguments...
  local name="$1"; shift
  echo "$(date '+%F %T') start $name" >> "$logs/sub_ruleA.log"
  "$main/scripts/tools/mem_run.sh" 12 env -u PYTHONPATH OMP_NUM_THREADS=4 taskset -c 0-4 \
    "$main/scripts/tools/gpu_lock.sh" shared uv run python -u scripts/scale_lookup/bench.py "$@" --gpu-gb 8 \
    >> "$logs/sub_ruleA_$name.log" 2>&1
  echo "$(date '+%F %T') end $name: exit $?" >> "$logs/sub_ruleA.log"
}
for q in k13 n0526; do
  for d in sub256 sub512; do
    run "null_${q}_$d" nullstat --qset "$q" --design "$d"
  done
done
L=inplace:fmt=f32,sub=1
run k13_steps run --qset k13 --step 10+30 --variants member=65536+ccap=256,member=65536+ccap=512 --tag _subf --lookup "$L"
run n0526_steps run --qset n0526 --step 10+30 --variants member=65536+ccap=256,member=65536+ccap=512 --tag _subf --lookup "$L"
