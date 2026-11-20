#!/usr/bin/env bash
# All frozen satellite runs, tune part then report part (one run per row each).
set -uo pipefail
cd "$(dirname "$0")/../.."
for P in tune report; do
  for W in map distract mixed; do
    PART=$P bash scripts/aerial/sat_final.sh $W
  done
done
