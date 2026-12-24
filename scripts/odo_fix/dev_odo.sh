#!/usr/bin/env bash
# Odometry variants on the development drives (docs/odo_fix.md): short road (all 9 query drives), city route (the
# 4 query drives with the most bad windows of the stored odometry). Processor only, 3 threads.
set -u
cd "$(dirname "$0")/../.."
run() { scripts/tools/mem_run.sh 6 env -u PYTHONPATH uv run python scripts/odo_fix/odo.py run "$@" --variants rerun,A,B,C,ABC; }
run 2024-12-04-14-34 2024-12-04-14-38 2024-12-04-14-44 2024-12-04-14-50 2024-12-04-14-59 2024-12-04-15-04 2024-12-04-15-10 2024-12-04-15-19 2024-12-04-15-24
run 2024-12-03-13-13 2024-12-10-12-56 2024-12-10-12-38 2024-12-10-12-07
