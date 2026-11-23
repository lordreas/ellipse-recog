#!/usr/bin/env bash
# Night 2026-11-23, agent features: E3 then E2 after E1 (pass the PID of E1 to wait for).
set -uo pipefail
cd "$(dirname "$0")/../.."
[ -n "${1:-}" ] && tail --pid="$1" -f /dev/null
bash scripts/aerial/ft_e.sh E3
bash scripts/aerial/ft_e.sh E2
