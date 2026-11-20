#!/usr/bin/env bash
# Union caches of a distractor map: the part caches in two parallel shards, then the union and the chance table
# (scripts/cross/cross.py union), with the peak RAM of every step.
#   scripts/cross/scale_build.sh <method> <map> [<map> ...]
set -uo pipefail
root="$(cd "$(dirname "$0")/../.." && pwd)"
cd "$root"
export WORK_ROOT="${WORK_ROOT:-$root/data/work}" BOREAS_ROOT="${BOREAS_ROOT:-$root/data/boreas}"
method="$1"; shift
logs="$WORK_ROOT/demos/cross/logs"
mkdir -p "$logs"
run() {   # <log> <args...>
  local log="$1"; shift
  /usr/bin/time -v env OMP_NUM_THREADS=1 nice -n 10 scripts/tools/mem_run.sh 10 env -u PYTHONPATH uv run python \
    scripts/cross/cross.py union "$@" --methods "$method" > "$log" 2>&1
  echo "exit $? $*"; grep -E "union of|chance|shard|Maximum resident|Elapsed \(wall|Killed|rror" "$log"
}
for m in "$@"; do
  run "$logs/union-$m-$method-s0.log" --map "joint:$m" --shard 0/2 &
  run "$logs/union-$m-$method-s1.log" --map "joint:$m" --shard 1/2 &
  wait
  run "$logs/union-$m-$method.log" --map "joint:$m"
done
