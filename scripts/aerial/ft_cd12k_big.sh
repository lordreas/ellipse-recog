#!/usr/bin/env bash
# Night 2026-11-23, agent features: the dense count set (harris05_d12k_ow4) on 100 and 625 km2 (tune, cap 64M), each
# as soon as the extraction of its box is complete.
set -uo pipefail
cd "$(dirname "$0")/../.."
for K in 5 12.5; do
  until env -u PYTHONPATH uv run python scripts/aerial/bigmap_frontend.py --half-km $K --detectors harris05_d12k_ow4 --left; do
    sleep 120
  done
  CVAR=d_harris05_d12k_ow4_z19 TAG=_cd12k bash scripts/aerial/ft_runs.sh $K c64_f10n10
done
