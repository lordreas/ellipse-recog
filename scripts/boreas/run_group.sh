#!/usr/bin/env bash
# One method group of the main comparison: scripts/boreas/run_group.sh TAG NAME METHOD...
set -uo pipefail
cd "$(dirname "$0")/../.."
TAG=$1; NAME=$2; shift 2
export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 MKL_NUM_THREADS=2
env -u PYTHONPATH uv run python -m ellipse_recog.eval.run --config configs/boreas/main.toml \
    --run-id "$TAG-$NAME" --resume --methods "$@" > "data/work/logs/run-$TAG-$NAME.log" 2>&1
echo "group $NAME exit $?"
