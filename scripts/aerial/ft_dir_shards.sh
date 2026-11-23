#!/usr/bin/env bash
# Start some shards of the direction front-end (so that other jobs keep their threads):
#   N=6 bash scripts/aerial/ft_dir_shards.sh 24.8 0 1 2      # shards 0-2 of 6 now, the others later
set -uo pipefail
cd "$(dirname "$0")/../.."
K=$1
shift
N=${N:-6}
LOG=/home/leonard/git/ellipse-recog/data/work/demos/aerial
for s in "$@"; do
  OMP_NUM_THREADS=1 nice -n 10 scripts/tools/mem_run.sh 3 env -u PYTHONPATH uv run python scripts/aerial/bigmap_frontend.py \
    --half-km "$K" --detectors ${DETS:-harris05_d5k_ow4} --shard "$s/$N" > "$LOG/ft_dir24_$s.log" 2>&1 &
done
wait
