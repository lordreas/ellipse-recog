#!/usr/bin/env bash
# Night 2026-11-23, agent features: the runs that choose the variant to freeze (tune): count test 5 deg with count
# radius 2 / 2.5 / 3 m (window 4 m), and the 6 m window with 3 m, on 1.27, 25 and 100 km2.
set -uo pipefail
cd "$(dirname "$0")/../.."
R=scripts/aerial/ft_runs.sh
for K in F 2.5 5; do
  bash $R $K c64_f10n5_r30 c64_f10n5 c64_f10n5_r25
  VARIANT=d_harris05_d5k_ow6_z19 MAPDIR=harris05_d5k_ow6 TAG=_ow6 bash $R $K c64_f10n5_r30
done
