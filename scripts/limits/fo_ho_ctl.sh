#!/usr/bin/env bash
# The control steps of the held-out run (step 3 of `fo_ho_run.sh gpu`, the same four commands and logs) under ONE
# shared GPU lock: other agents' exclusive timing jobs took the lock between the single steps (about 20 min each), so
# the four steps (about 25 min together) run in one go. Only the scheduling differs.
#   bash scripts/limits/fo_ho_ctl.sh            (inside: scripts/tools/gpu_lock.sh shared ...)
set -euo pipefail
cd "$(dirname "$0")/../.."
logs=data/work/demos/limits/fo/logs
D1='{"engine.query_cap": 4096}'
for s in ho sameall; do
  env -u PYTHONPATH uv run python scripts/limits/fo_run.py --tag hod1 --tweak "$D1" --no-ref --no-objcount \
    --set "$s" --control > "$logs/ho-hod1-$s-ctl.log" 2>&1
  env -u PYTHONPATH uv run python scripts/limits/fo_run.py --tag horef8 --B 8 --set "$s" --control \
    > "$logs/ho-horef8-$s-ctl.log" 2>&1
done
