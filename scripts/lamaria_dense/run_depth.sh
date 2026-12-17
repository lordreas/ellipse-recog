#!/usr/bin/env bash
# Dense depth of the given sequences, one GPU hold per shard (about 2 min each). Usage: run_depth.sh <seq>...
set -u
cd "$(dirname "$0")"
R=/home/leonard/git/ellipse-recog
PY="env -u PYTHONPATH OMP_NUM_THREADS=4 nice -n 10 $R/.venv/bin/python"
for s in "$@"; do
  n=$($PY depth_run.py --seq "$s" 2>/dev/null | tail -1)
  for ((i=0; i<n; i++)); do
    $R/scripts/tools/mem_run.sh 8 $R/scripts/tools/gpu_lock.sh shared $PY depth_run.py --seq "$s" --shard $i 2>&1 | grep -v -i warn
  done
done
echo DONE "$@"
