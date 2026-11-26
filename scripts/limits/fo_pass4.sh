#!/usr/bin/env bash
# The combined list variant (query cap 4,096 and tolerance 1.0 m) and the guard sets of d1 and d13
# (docs/lidar_fw_opposite.md), each under its own shared GPU lock.
#   bash scripts/limits/fo_pass4.sh
set -euo pipefail
cd "$(dirname "$0")/../.."
logs=data/work/demos/limits/fo/logs
lock() { scripts/tools/gpu_lock.sh shared scripts/tools/mem_run.sh 10 "$@"; }
lock bash scripts/limits/fo_pass2.sh d13 '{"engine.query_cap": 4096, "engine.hash_radius": 1.0}' > "$logs/pass2-d13.log" 2>&1
lock bash scripts/limits/fo_pass3.sh d1q4k '{"engine.query_cap": 4096}' > "$logs/pass3-d1q4k.log" 2>&1
lock bash scripts/limits/fo_pass3.sh d13 '{"engine.query_cap": 4096, "engine.hash_radius": 1.0}' > "$logs/pass3-d13.log" 2>&1
