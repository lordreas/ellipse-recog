#!/usr/bin/env bash
# Night 2026-11-23, agent features, item 3 (a front-end change for the queries that never reach the list), tune,
# flight area and 25 km2, against the frozen variant (c64_f10n10):
#  - a second landmark type mixed in: LSD junctions or long-line mid points (their line direction modulo 90 deg),
#    in the query and in the map (map variant of the union, its own directions);
#  - denser corners counted on the query side only (12,000 / 8,000 per km2 against the frozen 5,000 per km2 map;
#    the triples stay 5,000 per km2).
set -uo pipefail
cd "$(dirname "$0")/../.."
R=scripts/aerial/ft_runs.sh
for U in u_h5ko4_lsdj_z19 u_h5ko4_lsdm_z19; do
  for K in F 2.5; do
    VARIANT=$U MAPV=$U MAPDIR=self TAG=_$U bash $R $K c64_f10n10
  done
done
for D in d12k d8k; do
  for K in F 2.5; do
    CVAR=d_harris05_${D}_ow4_z19 CMV=d_harris05_d5k_ow4_z19 TAG=_qc$D bash $R $K c64_f10n10
  done
done
