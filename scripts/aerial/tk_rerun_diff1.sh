#!/usr/bin/env bash
# Rerun of k3-diff1 on the 100 km2 single map without the oracle numbers (the first run stopped with out-of-memory in
# the oracle part at the 4.5 GB cap; tune only).
set -uo pipefail
cd "$(dirname "$0")/../.."
EXTRA="--no-oracle" SLOT=a bash scripts/aerial/tk_batch.sh 100 k3-diff1
