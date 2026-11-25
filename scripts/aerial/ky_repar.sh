#!/usr/bin/env bash
# Stop the processes of a piece run started by ky_par.sh (step STEP, tag TAG) and start its remaining pieces again in K
# processes (agent "key").
#   STEP=t12q4k_b2048_2460 TAG=ky_h24800_p5o200_dircd12k_h25_kbL_t12q4k_b2048 N=100 K=3 CAPS="3.0 3.0 3.0" \
#       OUTDIR=<dir> bash scripts/aerial/ky_repar.sh
set -uo pipefail
cd "$(dirname "$0")/../.."
pkill -f "[k]y_runs.sh $STEP"
pkill -f "[t]ag $TAG "
sleep 10
exec bash scripts/aerial/ky_par.sh
