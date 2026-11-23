#!/usr/bin/env bash
# Night 2026-11-23, agent features: after the freeze runs (pass their PID): 625 km2 with the frozen config and the
# baseline, then the decision checks on the flight area.
set -uo pipefail
cd "$(dirname "$0")/../.."
[ -n "${1:-}" ] && tail --pid="$1" -f /dev/null
R=scripts/aerial/ft_runs.sh
bash $R 12.5 c64_f10n10 c64
bash scripts/aerial/ft_decision.sh
