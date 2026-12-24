#!/usr/bin/env bash
# Development chain of docs/odo_fix.md after the probes: variant A on the 8 remaining short-road drives, windows of
# all variants, then the accumulated query with the A windows (city route: the 4 drives, queries with a bad window
# under the stored odometry plus a fixed-seed sample of 2,000; short road: all queries).
set -u
cd "$(dirname "$0")/../.."
py() { scripts/tools/mem_run.sh 8 env -u PYTHONPATH uv run python "$@"; }
gpu() { scripts/tools/gpu_lock.sh shared scripts/tools/mem_run.sh 10 env -u PYTHONPATH uv run python "$@"; }
SHORT="2024-12-04-14-34 2024-12-04-14-38 2024-12-04-14-44 2024-12-04-14-50 2024-12-04-14-59 2024-12-04-15-04 2024-12-04-15-10 2024-12-04-15-19 2024-12-04-15-24"
GLEN="2024-12-03-13-13 2024-12-10-12-56 2024-12-10-12-38 2024-12-10-12-07"
py scripts/odo_fix/odo.py run 2024-12-04-14-38 2024-12-04-14-44 2024-12-04-14-50 2024-12-04-14-59 2024-12-04-15-04 2024-12-04-15-10 2024-12-04-15-19 2024-12-04-15-24 --variants A
py scripts/odo_fix/evaluate.py windows base,A $SHORT $GLEN
gpu scripts/odo_fix/evaluate.py acc short A $SHORT
gpu scripts/odo_fix/evaluate.py acc glen A $GLEN --only base --tag _bad
gpu scripts/odo_fix/evaluate.py acc glen A $GLEN --sample 500 --tag _sample
echo CHAIN DONE
