#!/usr/bin/env bash
# One run of design D1 (U + cell_cap 4096 + member_cap 65536) on the TEST query sets of the map-size study
# (docs/scale_lookup.md section 10). In-map steps under the exclusive GPU lock (times), out-of-map steps shared.
set -uo pipefail
here="$(cd "$(dirname "$0")" && pwd)"
repo="$(cd "$here/../.." && pwd)"
main="${MAIN_CHECKOUT:-/home/leonard/git/ellipse-recog}"
export WORK_ROOT="$main/data/work"
logs="$main/data/work/demos/scale_lookup/logs"
mkdir -p "$logs"
cd "$repo"
V=member=65536+ccap=4096
run() {   # lock, log name, bench arguments...
  local lock="$1" name="$2"; shift 2
  echo "$(date '+%F %T') start $name" >> "$logs/test_d1.log"
  "$main/scripts/tools/mem_run.sh" 12 env -u PYTHONPATH OMP_NUM_THREADS=4 taskset -c 0-4 \
    "$main/scripts/tools/gpu_lock.sh" "$lock" uv run python -u scripts/scale_lookup/bench.py "$@" --gpu-gb 8 \
    >> "$logs/test_d1_$name.log" 2>&1
  echo "$(date '+%F %T') end $name: exit $?" >> "$logs/test_d1.log"
}
run shared nullstat_kitti00 nullstat --qset t_kitti00
run shared nullstat_dcc02 nullstat --qset t_dcc02
# answers, reads, candidates: all 1,000 queries per step (shared lock; the answers do not depend on the lock)
for q in t_kitti00 t_dcc02 t_nclt0204; do
  run shared "${q}_all" run --qset "$q" --step own+10+30+100+x10+x30+x100 --variants "$V"
done
# times: 400 queries evenly spread, in-map steps, exclusive lock
for q in t_kitti00 t_dcc02 t_nclt0204; do
  run exclusive "${q}_ex" run --qset "$q" --step own+10+30+100 --variants "$V" --limit 400 --tag _ex
done
