#!/usr/bin/env bash
# Split counts of the accumulated query on the Road Trip development routes (docs/fp_audit.md).
set -u
cd "$(dirname "$0")/../.."
run() { scripts/tools/gpu_lock.sh shared scripts/tools/mem_run.sh 10 env -u PYTHONPATH uv run python scripts/fp_audit/objcount.py "$@"; }
run accviews rt_short_map
run accqueries rt_short_map --sample 3000
run accviews rt_glen_map
run accqueries rt_glen_map --sample 4000
