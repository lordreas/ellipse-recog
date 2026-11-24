#!/usr/bin/env bash
# Slot-b chain of the lead's priorities (2026-11-24 23:00; tune only): after the process given (the 625 km2 pair
# batch), the scale-free triple with the unknown flight height at 625 and 2,460 km2 (control by omission in the same
# run), then the pairs at 2,460 km2.   bash scripts/aerial/tk_chain_b.sh <pid>
set -uo pipefail
cd "$(dirname "$0")/../.."
[ $# -ge 1 ] && tail --pid="$1" -f /dev/null
EXTRA="--scale-test" bash scripts/aerial/tk_batch.sh 625 k3f-rel012-r0.06
EXTRA="--scale-test" bash scripts/aerial/tk_batch.sh 2460 k3f-rel012-r0.06
bash scripts/aerial/tk_batch.sh 2460 k2-rel01-key
