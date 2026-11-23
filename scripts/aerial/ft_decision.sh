#!/usr/bin/env bash
# Night 2026-11-23, agent features: the bound with the direction count (tune, flight area): eps 0.1, no local term,
# and the not-in-map test (map per query without the landmarks within 150 m) for each.
set -uo pipefail
cd "$(dirname "$0")/../.."
R=scripts/aerial/ft_runs.sh
bash $R F c64_f10n10_e1 c64_f10n10_nl c64_f10n5_nl
NIM=150 TAG=-nim bash $R F c64_f10n10 c64_f10n10_e1 c64_f10n10_nl c64_f10n5_nl
