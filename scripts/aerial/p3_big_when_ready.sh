#!/usr/bin/env bash
# Part 3: for each half width (km), wait until the larger-map front-end has every chunk of that box, then run the
# frozen reference on tune and report (p3_final_big.sh) and the candidate-cap check on tune (p3_capcheck.sh).
# The front-end must run at the same time (bigmap_frontend.py --watch), and the tiles of the box must come.
#   bash scripts/aerial/p3_big_when_ready.sh 5 12.5 25
set -uo pipefail
cd "$(dirname "$0")/../.."
for K in "$@"; do
  until env -u PYTHONPATH uv run python scripts/aerial/bigmap_frontend.py --half-km "$K" --detectors harris05_d5k --left; do
    sleep 300
  done
  date
  bash scripts/aerial/p3_final_big.sh "$K"
  CAPS="${CAPS:-16m 64m}" bash scripts/aerial/p3_capcheck.sh "$K"
done
