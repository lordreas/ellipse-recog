#!/usr/bin/env bash
# The three F2d list variants of docs/lidar_fw_opposite.md, each under its own shared GPU lock (about 13 min each).
#   bash scripts/limits/fo_pass2_all.sh
set -euo pipefail
cd "$(dirname "$0")/../.."
logs=data/work/demos/limits/fo/logs
one() {
  scripts/tools/gpu_lock.sh shared scripts/tools/mem_run.sh 10 bash scripts/limits/fo_pass2.sh "$1" "$2" \
    > "$logs/pass2-$1.log" 2>&1
}
one d1q4k '{"engine.query_cap": 4096}'
one d2t12 '{"engine.query_cap": 4096, "engine.extra.query_take": 12}'
one d3h10 '{"engine.hash_radius": 1.0}'
