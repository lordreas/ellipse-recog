#!/usr/bin/env bash
# Engine caches and chance tables of joint maps on the processor, one after the other (docs/cross_dataset.md).
#   scripts/cross/prebuild.sh no-gs no-cc ...
set -uo pipefail
root="$(cd "$(dirname "$0")/../.." && pwd)"
cd "$root"
export WORK_ROOT="${WORK_ROOT:-$root/data/work}" BOREAS_ROOT="${BOREAS_ROOT:-$root/data/boreas}"
mkdir -p "$WORK_ROOT/demos/cross/logs"
for m in "$@"; do
  log="$WORK_ROOT/demos/cross/logs/prebuild-$m.log"
  /usr/bin/time -v env OMP_NUM_THREADS=1 nice -n 10 scripts/tools/mem_run.sh 10 env -u PYTHONPATH uv run python \
    scripts/cross/cross.py prebuild --map "joint:$m" > "$log" 2>&1
  grep -E "map tuples|Maximum resident|Elapsed \(wall" "$log"
done
