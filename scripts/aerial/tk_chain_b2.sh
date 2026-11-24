#!/usr/bin/env bash
# Slot-b chain (replaces tk_chain_b.sh; tune only): after the process given (the 625 km2 pair batch), the scale-free
# triple with the unknown flight height at 625 km2 (all 204 queries) and at 2,460 km2 (every second query, 102: the
# time per piece-query is 10 times that of the reference runs under tonight's GPU load), then the pairs at 2,460 km2
# (every second query). Controls by omission in the same runs.   bash scripts/aerial/tk_chain_b2.sh <pid>
set -uo pipefail
cd "$(dirname "$0")/../.."
[ $# -ge 1 ] && tail --pid="$1" -f /dev/null
EXTRA="--scale-test" bash scripts/aerial/tk_batch.sh 625 k3f-rel012-r0.06
EXTRA="--scale-test --every 2" bash scripts/aerial/tk_batch.sh 2460 k3f-rel012-r0.06
EXTRA="--every 2" bash scripts/aerial/tk_batch.sh 2460 k2-rel01-key
