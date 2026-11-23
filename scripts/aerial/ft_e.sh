#!/usr/bin/env bash
# Night 2026-11-23, agent features, the lead's E1-E3 (tune, 25 and 100 km2 single maps; frozen variant + dense count;
# single images with the query cap 1,024, strips of 7 with 4,096):
#   bash scripts/aerial/ft_e.sh E1|E2|E3 [sizes...]
set -uo pipefail
cd "$(dirname "$0")/../.."
R=scripts/aerial/ft_runs.sh
E=$1
shift
for K in ${@:-2.5 5}; do
  case $E in
    E1) SEL=" " TAG=_cd12k_nosel STRIPS=0 CVAR=d_harris05_d12k_ow4_z19 bash $R $K c64_f10n10
        SEL=" " TAG=_cd12k_nosel STRIPS=3 CVAR=d_harris05_d12k_ow4_z19 bash $R $K c64_q4k_f10n10 ;;
    E2) for T in 12 16; do
          MAPTAKE=$T TAG=_cd12k_mt$T STRIPS=0 CVAR=d_harris05_d12k_ow4_z19 bash $R $K c64_f10n10
          MAPTAKE=$T TAG=_cd12k_mt$T STRIPS=3 CVAR=d_harris05_d12k_ow4_z19 bash $R $K c64_q4k_f10n10
        done ;;
    E3) for H in 25 30; do
          TAG=_cd12k STRIPS=0 CVAR=d_harris05_d12k_ow4_z19 bash $R $K c64_h${H}_f10n10
          TAG=_cd12k STRIPS=3 CVAR=d_harris05_d12k_ow4_z19 bash $R $K c64_q4k_h${H}_f10n10
        done ;;
  esac
done
