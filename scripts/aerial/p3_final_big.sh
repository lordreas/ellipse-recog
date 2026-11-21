#!/usr/bin/env bash
# Part 3, frozen reference on the REAL larger maps (zoom-19 tiles of the download), tune and report:
#   bash scripts/aerial/p3_final_big.sh 2.5 5          # half widths in km of boxes whose chunks are all done
set -uo pipefail
cd "$(dirname "$0")/../.."
for P in tune report; do
  PART=$P bash scripts/aerial/p3_final.sh big "$@"
done
