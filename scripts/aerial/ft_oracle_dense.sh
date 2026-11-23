#!/usr/bin/env bash
# Night 2026-11-23, agent features: oracle count at the true pose against the best of 64 random poses on the 625 km2
# map (frozen 5,000 per km2 with directions), with 5,000 / 8,000 / 12,000 corners per km2 on the query side.
set -uo pipefail
cd "$(dirname "$0")/../.."
LOG=/home/leonard/git/ellipse-recog/data/work/demos/aerial
for D in d5k d8k d12k; do
  OMP_NUM_THREADS=1 nice -n 10 scripts/tools/mem_run.sh 8 env -u PYTHONPATH uv run python scripts/aerial/ft_oracle_count.py \
    --map big_d_harris05_d5k_z19 --half 12500 --poses 64 --variant d_harris05_${D}_ow4_z19 > $LOG/ft_oracle_q$D.log 2>&1
  grep -E "^r2:|^r2_dir10|^r2_dir5" $LOG/ft_oracle_q$D.log | sed "s/^/$D /"
done
