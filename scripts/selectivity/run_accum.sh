#!/usr/bin/env bash
# Robustness, candidate (c): accumulated query of the final design at own map, 100 km, 1,000 km and x100 (n0526).
set -uo pipefail
cd "$(dirname "$0")"
for st in own 100 1000 x100; do ./job.sh "acc_$st" gpu accum_run.py run --step "$st" || echo "failed acc $st"; done
echo accum done
