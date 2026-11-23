#!/usr/bin/env bash
# Night 2026-11-23, agent features: the tighter count test (5 deg) and the 6 m direction window on tune, after the
# M1 runs (pass the PID of a job to wait for first).
#   bash scripts/aerial/ft_m1b.sh [pid]
set -uo pipefail
cd "$(dirname "$0")/../.."
[ -n "${1:-}" ] && tail --pid="$1" -f /dev/null
R=scripts/aerial/ft_runs.sh
bash $R F c64_f10n5 c64_f5n5 c64_f10n7h
bash $R 2.5 c64_f10n5
bash $R 5 c64_f10n5
for K in F 2.5 5; do
  VARIANT=d_harris05_d5k_ow6_z19 MAPDIR=harris05_d5k_ow6 TAG=_ow6 bash $R $K c64_f10n5
done
bash $R 12.5 c64_f10n5
VARIANT=d_harris05_d5k_ow6_z19 MAPDIR=harris05_d5k_ow6 TAG=_ow6 bash $R 12.5 c64_f10n5
