#!/usr/bin/env bash
# Slot-c chain (GPU total 12 GB from 23:10; tune only): the triples with 2 and 1 direction differences at 2,460 km2
# (every second query), the ablation rows of the lead's message of 23:35.
set -uo pipefail
cd "$(dirname "$0")/../.."
SLOT=c GPU_GB=3.5 EXTRA="--every 2" bash scripts/aerial/tk_batch.sh 2460 k3-diff12 k3-diff1
