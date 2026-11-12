#!/bin/bash
# Run engine variants one after another (one stream), then the tuned line (decide.py).
# Usage: scripts/vio/queue.sh "<variant> <run_engine args...>" ["<variant> <args...>" ...]
REPO=$(cd "$(dirname "$0")/../.." && pwd)
cd "$REPO"
export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 MKL_NUM_THREADS=2
for spec in "$@"; do
  eval "set -- $spec"
  v=$1; shift
  scripts/tools/mem_run.sh 10 env -u PYTHONPATH uv run python scripts/vio/run_engine.py --source okvis --gpu-gb 1.8 --variant "$v" "$@" \
    > "data/work/demos/euroc/logs/run_$v.log" 2>&1
  scripts/tools/mem_run.sh 4 env -u PYTHONPATH uv run python scripts/vio/decide.py "$v" --by-room > "data/work/demos/euroc/logs/decide_$v.log" 2>&1
  echo "$v finished"
done
