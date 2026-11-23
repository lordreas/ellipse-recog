#!/usr/bin/env bash
# Night 2026-11-23, agent features, milestone M1: the CUDA triples with and without the edge directions on tune,
# flight area (1.27 km2), 25, 100 and 625 km2 (cap 64M; lookup tolerance 2 m and 1.5 m).
#   bash scripts/aerial/ft_m1.sh small     # 1.27, 25 and 100 km2
#   bash scripts/aerial/ft_m1.sh big       # 625 km2 (needs the directions of the +-12.5 km box)
set -uo pipefail
cd "$(dirname "$0")/../.."
R=scripts/aerial/ft_runs.sh
if [ "${1:-small}" = small ]; then
  bash $R F c64 c64_f10n10 c64_f10 c64_n10 c64_h15 c64_h15_f10n10
  bash $R 2.5 c64 c64_f10n10 c64_h15 c64_h15_f10n10
  bash $R 5 c64 c64_f10n10 c64_f10 c64_n10 c64_h15 c64_h15_f10n10
else
  bash $R 12.5 c64_h15_f10n10 c64_f10n10 c64_h15 c64
fi
