#!/usr/bin/env bash
# Night 2026-11-23, agent features: strips of 7 with the query cap of 4,096 on 625 km2 (tune), frozen variant plus the
# dense count set.
set -uo pipefail
cd "$(dirname "$0")/../.."
STRIPS=3 CVAR=d_harris05_d12k_ow4_z19 TAG=_cd12k bash scripts/aerial/ft_runs.sh 12.5 c64_q4k_f10n10
# the same strips on 100 km2 and the not-in-map test on the flight area
STRIPS=3 CVAR=d_harris05_d12k_ow4_z19 TAG=_cd12k bash scripts/aerial/ft_runs.sh 5 c64_q4k_f10n10
STRIPS=3 NIM=150 CVAR=d_harris05_d12k_ow4_z19 TAG=_cd12k-nim bash scripts/aerial/ft_runs.sh F c64_q4k_f10n10
