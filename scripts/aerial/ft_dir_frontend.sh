#!/usr/bin/env bash
# Package A (night 2026-11-23): edge directions of the frozen Harris corners over the larger map, in N parallel jobs
# (same points as harris05_d5k; o4 with windows of 4 m and 6 m). Resumable.
#   N=5 bash scripts/aerial/ft_dir_frontend.sh 12.5
#   N=5 DETS=harris05_d5k_ow4 bash scripts/aerial/ft_dir_frontend.sh 24.8     # the whole complete box (2,460 km2)
set -uo pipefail
cd "$(dirname "$0")/../.."
K=${1:-12.5}
N=${N:-5}
LOG=/home/leonard/git/ellipse-recog/data/work/demos/aerial
for ((s = 0; s < N; s++)); do
  OMP_NUM_THREADS=1 nice -n 10 scripts/tools/mem_run.sh 3 env -u PYTHONPATH uv run python scripts/aerial/bigmap_frontend.py \
    --half-km "$K" --detectors ${DETS:-harris05_d5k_ow4 harris05_d5k_ow6} --shard "$s/$N" > "$LOG/ft_dir_frontend_$s.log" 2>&1 &
done
wait
env -u PYTHONPATH uv run python scripts/aerial/bigmap_frontend.py --half-km "$K" --detectors ${DETS:-harris05_d5k_ow4 harris05_d5k_ow6} --left
