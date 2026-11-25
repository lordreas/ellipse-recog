#!/usr/bin/env bash
# Starts (c) of the strip runs after the given processes (the two (a) processes), with two processes (tune only).
set -uo pipefail
cd "$(dirname "$0")/../.."
for p in "$@"; do tail --pid="$p" -f /dev/null; done
NPROC=${NPROC:-2} EVERY=${EVERY:-1} bash scripts/aerial/tk_strips_c.sh
