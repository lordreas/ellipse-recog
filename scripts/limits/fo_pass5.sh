#!/usr/bin/env bash
# The guard sets of the list variants d2 and d3 (docs/lidar_fw_opposite.md), each under its own shared GPU lock.
#   bash scripts/limits/fo_pass5.sh
set -euo pipefail
cd "$(dirname "$0")/../.."
logs=data/work/demos/limits/fo/logs
lock() { scripts/tools/gpu_lock.sh shared scripts/tools/mem_run.sh 10 "$@"; }
lock bash scripts/limits/fo_pass3.sh d2t12 '{"engine.query_cap": 4096, "engine.extra.query_take": 12}' > "$logs/pass3-d2t12.log" 2>&1
lock bash scripts/limits/fo_pass3.sh d3h10 '{"engine.hash_radius": 1.0}' > "$logs/pass3-d3h10.log" 2>&1
