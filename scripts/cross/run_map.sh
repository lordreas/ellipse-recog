#!/usr/bin/env bash
# All query packs of the joint map against one map, one GPU job per method (shared GPU lock, 10 GB RAM limit).
#   scripts/cross/run_map.sh <map spec, e.g. joint:all5> <run id> <gpu GB> [methods...] [-- extra args of cross.py run]
# Logs in data/work/demos/cross/logs/<run id>-<method>.log.
set -uo pipefail
root="$(cd "$(dirname "$0")/../.." && pwd)"
cd "$root"
export WORK_ROOT="${WORK_ROOT:-$root/data/work}" BOREAS_ROOT="${BOREAS_ROOT:-$root/data/boreas}"
map="$1"; run="$2"; gb="$3"; shift 3
methods=(); extra=()
while [ $# -gt 0 ]; do
  if [ "$1" = "--" ]; then shift; extra=("$@"); break; fi
  methods+=("$1"); shift
done
[ ${#methods[@]} -eq 0 ] && methods=(v3_quat_nb_q ours_gpu_tri_comb)
packs=(${PACKS:-gs-val gs-test fw cc venman d2})
mkdir -p "$WORK_ROOT/demos/cross/logs"
for m in "${methods[@]}"; do
  log="$WORK_ROOT/demos/cross/logs/$run-$m.log"
  OMP_NUM_THREADS=1 nice -n 10 scripts/tools/gpu_lock.sh shared scripts/tools/mem_run.sh 10 env -u PYTHONPATH uv run \
    python scripts/cross/cross.py run --map "$map" --packs "${packs[@]}" --methods "$m" --run-id "$run" --gpu-gb "$gb" \
    "${extra[@]}" > "$log" 2>&1
  echo "exit $? $m"; grep -v Warning "$log" | grep -E "^cross-|Error|error" | tail -12
done
