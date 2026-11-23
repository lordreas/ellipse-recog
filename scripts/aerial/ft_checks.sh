#!/usr/bin/env bash
# Night 2026-11-23, agent features: tune checks around the frozen variant on the flight area (F) and 25 km2.
#   bash scripts/aerial/ft_checks.sh
set -uo pipefail
cd "$(dirname "$0")/../.."
R=scripts/aerial/ft_runs.sh
# 1. more corners on the query side only (the map stays the frozen 5,000 per km2 with its directions)
for D in d8k d12k; do
  for K in F 2.5; do
    VARIANT=d_harris05_${D}_ow4_z19 TAG=_q$D bash $R $K c64_f10n10
  done
done
# 2. a denser set in the count only (query and map of the count; the triples stay 5,000 per km2)
for D in d8k d12k; do
  CVAR=d_harris05_${D}_ow4_z19 TAG=_c$D bash $R F c64_f10n10
done
# 3. tolerances of the direction tests, count radius 1.5 m, lookup tolerance 2.5 m, take 10
bash $R F c64_f7n7 c64_f15n15 c64_f15n10 c64_f10n10_r15 c64_h25_f10n10 c64_t10_f10n10
bash $R 2.5 c64_f15n10 c64_h25_f10n10
