#!/usr/bin/env bash
# Second part of the development odometry (docs/odo_fix.md): the 8 short-road drives after the crash of the first
# chain at drive 2024-12-04-14-38 (eigenvalues of a non-finite information matrix; guarded since).
set -u
cd "$(dirname "$0")/../.."
scripts/tools/mem_run.sh 6 env -u PYTHONPATH uv run python scripts/odo_fix/odo.py run 2024-12-04-14-38 2024-12-04-14-44 2024-12-04-14-50 2024-12-04-14-59 2024-12-04-15-04 2024-12-04-15-10 2024-12-04-15-19 2024-12-04-15-24 --variants rerun,A,B,C,ABC
