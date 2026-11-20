#!/usr/bin/env bash
# Union caches (scripts/cross/cross.py union) of joint maps, one after the other, with the peak RAM of each step.
#   scripts/cross/union.sh <method> <map> [<map> ...]
set -uo pipefail
root="$(cd "$(dirname "$0")/../.." && pwd)"
cd "$root"
export WORK_ROOT="${WORK_ROOT:-$root/data/work}" BOREAS_ROOT="${BOREAS_ROOT:-$root/data/boreas}"
method="$1"; shift
mkdir -p "$WORK_ROOT/demos/cross/logs"
for m in "$@"; do
  log="$WORK_ROOT/demos/cross/logs/union-$m-$method.log"
  /usr/bin/time -v env OMP_NUM_THREADS=1 nice -n 10 scripts/tools/mem_run.sh 10 env -u PYTHONPATH uv run python \
    scripts/cross/cross.py union --map "joint:$m" --methods "$method" > "$log" 2>&1
  echo "exit $? $m $method"; grep -E "union of|chance|Maximum resident|Elapsed \(wall|Killed|Error" "$log"
done
