#!/usr/bin/env bash
# Run a script after a process ends:  bash scripts/aerial/ft_after.sh <pid> <script> [args...]
set -uo pipefail
cd "$(dirname "$0")/../.."
tail --pid="$1" -f /dev/null
shift
bash "$@"
