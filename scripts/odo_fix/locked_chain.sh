#!/usr/bin/env bash
# Locked run of docs/odo_fix.md, after the choice was frozen (data/work/demos/odo_fix/choice.json): variant A on the
# loop 2024-12-04 (all 4 drives), the farm (9) and the freeway (2); bad windows; accumulated query with the A
# windows: loop 2024-12-04 all queries, farm and freeway a fixed-seed sample of 400 per drive plus every query
# whose stored window was bad.
set -u
cd "$(dirname "$0")/../.."
py() { scripts/tools/mem_run.sh 8 env -u PYTHONPATH uv run python "$@"; }
gpu() { scripts/tools/gpu_lock.sh shared scripts/tools/mem_run.sh 10 env -u PYTHONPATH uv run python "$@"; }
L1204="2024-12-04-11-56 2024-12-04-12-08 2024-12-04-12-19 2024-12-04-12-34"
FARM="2025-07-18-14-55 2025-07-18-15-12 2025-07-18-15-30 2025-07-18-15-48 2025-07-18-16-05 2025-08-13-09-01 2025-08-13-09-21 2025-08-13-09-46 2025-08-13-10-36"
FREE="2025-08-13-11-52 2025-08-13-07-54"
py scripts/odo_fix/odo.py run $L1204 --variants A
py scripts/odo_fix/evaluate.py windows base,A $L1204
gpu scripts/odo_fix/evaluate.py acc l1204 A $L1204 &
( py scripts/odo_fix/odo.py run 2025-07-18-14-55 2025-07-18-15-12 2025-07-18-15-30 2025-07-18-15-48 2025-07-18-16-05 --variants A ) &
py scripts/odo_fix/odo.py run 2025-08-13-09-01 2025-08-13-09-21 2025-08-13-09-46 2025-08-13-10-36 --variants A
wait
py scripts/odo_fix/odo.py run 2025-08-13-11-52 --variants A &
py scripts/odo_fix/odo.py run 2025-08-13-07-54 --variants A &
py scripts/odo_fix/evaluate.py windows base,A $FARM
gpu scripts/odo_fix/evaluate.py acc farm A $FARM --only base --tag _bad
gpu scripts/odo_fix/evaluate.py acc farm A $FARM --sample 400 --tag _sample
wait
py scripts/odo_fix/evaluate.py windows base,A $FREE
gpu scripts/odo_fix/evaluate.py acc freeway A $FREE --only base --tag _bad
gpu scripts/odo_fix/evaluate.py acc freeway A $FREE --sample 400 --tag _sample
echo CHAIN DONE
