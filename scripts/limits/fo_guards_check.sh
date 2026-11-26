#!/usr/bin/env bash
# The check (c1, N = 128 in tail order) on the guard lists of a list variant, then its decision with the threshold of
# the tuning part (docs/lidar_fw_opposite.md). Two processes of one thread each.
#   bash scripts/limits/fo_guards_check.sh <lists tag>
set -euo pipefail
cd "$(dirname "$0")/../.."
tag="$1"
logs=data/work/demos/limits/fo/logs
for s in same gse; do
  OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 scripts/tools/mem_run.sh 4 env -u PYTHONPATH uv run python \
    scripts/limits/fo_check.py --runs "$tag-$s" --N 128 --order tail --tag c1 --part 0/1 > "$logs/check-c1-$tag-$s.log" 2>&1 &
done
wait
env -u PYTHONPATH uv run python scripts/limits/fo_check_eval.py --tag c1 --lists "$tag" --N 64 --from-N 128 --order tail \
  --guards same gse
