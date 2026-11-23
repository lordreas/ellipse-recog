#!/usr/bin/env bash
# Night 2026-11-23, agent features: tune checks around the edge directions on the flight area (F) and 25 km2.
#   bash scripts/aerial/ft_checks.sh
set -uo pipefail
cd "$(dirname "$0")/../.."
R=scripts/aerial/ft_runs.sh
for K in F 2.5; do
  bash $R $K c64_f7n7 c64_f15n15 c64_f15n10 c64_f10n10_r15 c64_h25_f10n10        # tolerances, count radius 1.5 m
  VARIANT=d_harris05_d5k_ow6_z19 MAPDIR=harris05_d5k_ow6 TAG=_ow6 bash $R $K c64_f10n10   # 6 m window
done
for D in d8k d12k; do                                                               # denser corners (flight area)
  VARIANT=d_harris05_${D}_ow4_z19 MAPV=d_harris05_${D}_ow4_z19 MAPDIR=harris05_${D}_ow4 TAG=_$D bash $R F c64 c64_f10n10
done
bash $R F c64_t10_f10n10                                                           # take 10 (flight area)
for D in d8k d12k; do                                                               # denser set in the count only
  CVAR=d_harris05_${D}_ow4_z19 TAG=_c$D bash $R F c64_f10n10
done
