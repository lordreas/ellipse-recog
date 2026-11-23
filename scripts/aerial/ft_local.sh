#!/usr/bin/env bash
# Night 2026-11-23, agent features: corners selected by a local rule (the strongest within 6 / 8 / 10 m) against the
# frozen top 5,000 per km2: detection on the drone images and the flight-area satellite chunks, then found again
# against chance (tune, 3 m), overall and for the three miss clusters (ft_local_split.py).
set -uo pipefail
cd "$(dirname "$0")/../.."
nice -n 10 scripts/tools/mem_run.sh 8 env -u PYTHONPATH uv run python scripts/aerial/det_run.py \
  --detectors harris05_l6 harris05_l8 harris05_l10 --zooms 19 --workers 2
OMP_NUM_THREADS=1 nice -n 10 scripts/tools/mem_run.sh 6 env -u PYTHONPATH uv run python scripts/aerial/diag.py --map sat \
  --part tune --every 1 --radius 3 --half 650 --variants d_harris05_l6_z19 d_harris05_l8_z19 d_harris05_l10_z19
env -u PYTHONPATH uv run python scripts/aerial/ft_local_split.py d_harris05_d5k_z19 d_harris05_l6_z19 d_harris05_l8_z19 \
  d_harris05_l10_z19
