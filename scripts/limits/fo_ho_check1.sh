#!/usr/bin/env bash
# The check of the held-out run for one list run, in 3 processes of one thread each (so that it can run while the GPU
# passes of fo_ho_run.sh go on; docs/lidar_fw_opposite.md section 13).
#   bash scripts/limits/fo_ho_check1.sh hod1-ho
set -euo pipefail
cd "$(dirname "$0")/../.."
name="$1"
logs=data/work/demos/limits/fo/logs
for k in 0 1 2; do
  OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 scripts/tools/mem_run.sh 4 env -u PYTHONPATH uv run \
    python scripts/limits/fo_check.py --runs "$name" --N 64 --order tail --tag c1 --part "$k/3" \
    > "$logs/check-ho-$name-$k.log" 2>&1 &
done
wait
