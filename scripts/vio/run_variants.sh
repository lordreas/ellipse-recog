#!/bin/bash
# V3 rows of the EuRoC demo: engine variants on the OKVIS2-X export, then the tuned line (decide.py).
# Usage: scripts/vio/run_variants.sh <config.toml> <variant-prefix> [extra run_engine args...]
# Runs two streams (full / gravity) in parallel; the timing is measured under load.
set -e
CFG=$1; PRE=$2; shift 2
REPO=$(cd "$(dirname "$0")/../.." && pwd)
cd "$REPO"
export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 MKL_NUM_THREADS=2
run() {
  env -u PYTHONPATH uv run python scripts/vio/run_engine.py --cfg "$CFG" --variant "$1" --source okvis \
    --set vote_dof=\"$2\" --gpu-gb 1.8 "${@:3}" > "data/work/demos/euroc/logs/run_$1.log" 2>&1
  env -u PYTHONPATH uv run python scripts/vio/decide.py "$1" --by-room > "data/work/demos/euroc/logs/decide_$1.log" 2>&1
}
run "${PRE}_full" full "$@" &
run "${PRE}_gravity" gravity "$@" &
wait
echo "done $PRE"
