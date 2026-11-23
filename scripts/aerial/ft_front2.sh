#!/usr/bin/env bash
# Night 2026-11-23, agent features: the dense count set (12,000 per km2 corners with o4 directions, query and map,
# used only in the count) on 25 km2 and the not-in-map test on the flight area; strips and single images.
set -uo pipefail
cd "$(dirname "$0")/../.."
[ -n "${1:-}" ] && tail --pid="$1" -f /dev/null
rm -f /home/leonard/git/ellipse-recog/data/work/demos/aerial/results/ft-tune-F-c64_f10n10_cd12k-nim-s*
R=scripts/aerial/ft_runs.sh
NIM=150 CVAR=d_harris05_d12k_ow4_z19 TAG=_cd12k-nim bash $R F c64_f10n10
until env -u PYTHONPATH uv run python scripts/aerial/bigmap_frontend.py --half-km 2.5 --detectors harris05_d12k_ow4 --left; do
  sleep 60
done
CVAR=d_harris05_d12k_ow4_z19 TAG=_cd12k bash $R 2.5 c64_f10n10
