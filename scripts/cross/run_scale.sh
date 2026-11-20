#!/usr/bin/env bash
# Step E (distractor test): the fixed query sample against a distractor map, one method, with the peak RAM of the run.
#   scripts/cross/run_scale.sh <map name> <method> [gpu GB]
# Sample: Glen Shields validation (all 523), every 20th freeway query, Christ Church (all), every 4th Venman and D2 query.
set -uo pipefail
root="$(cd "$(dirname "$0")/../.." && pwd)"
cd "$root"
export WORK_ROOT="${WORK_ROOT:-$root/data/work}" BOREAS_ROOT="${BOREAS_ROOT:-$root/data/boreas}"
map="$1"; method="$2"; gb="${3:-14}"
log="$WORK_ROOT/demos/cross/logs/cross-scale-$map-$method.log"
/usr/bin/time -v env OMP_NUM_THREADS=1 nice -n 10 scripts/tools/gpu_lock.sh shared scripts/tools/mem_run.sh 10 \
  env -u PYTHONPATH uv run python scripts/cross/cross.py run --map "joint:$map" --packs gs-val fw@20 cc venman@4 d2@4 \
  --methods "$method" --run-id "cross-scale-$map" --gpu-gb "$gb" > "$log" 2>&1
echo "exit $? $map $method"; grep -v Warning "$log" | grep -E "^cross-|Maximum resident|Elapsed \(wall|Killed|rror" | tail -12
