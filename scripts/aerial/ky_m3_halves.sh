#!/usr/bin/env bash
# One M3 variant at 2,460 km2 in two processes on the two halves of the 100 pieces (agent "key"; tune only), so that
# two GPU budgets of the agent work on it: half A pieces 0-49 (GPUGB_A), half B pieces 50-99 (GPUGB_B).
#   V=kbL_t12q4k GPUGB_A=2.5 GPUGB_B=1.0 bash scripts/aerial/ky_m3_halves.sh
set -uo pipefail
cd "$(dirname "$0")/../.."
V=${V:-kbL_t12q4k}
O=${OUTDIR:-/tmp}
KY_OMP=1 GPUGB=${GPUGB_B:-1.0} V=$V PIECES=$(seq -s, 50 99) bash scripts/aerial/ky_runs.sh m3_2460 > "$O/m3_2460_${V}_b.out" 2>&1 &
KY_OMP=1 GPUGB=${GPUGB_A:-2.5} V=$V PIECES=$(seq -s, 0 49) bash scripts/aerial/ky_runs.sh m3_2460 > "$O/m3_2460_${V}_a.out" 2>&1
wait
date
