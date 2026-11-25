#!/usr/bin/env bash
# Restart the M3 run at 2,460 km2 (variant V) on its remaining pieces in three processes (agent "key"; caps 2.5, 2.5,
# 1.0 GB = the agent's 6 GB): first stop the processes of the variant that run now.
#   V=kbL_t12q4k OUTDIR=<dir> bash scripts/aerial/ky_resplit.sh
set -uo pipefail
cd "$(dirname "$0")/../.."
V=${V:-kbL_t12q4k}
O=${OUTDIR:-/tmp}
TAG=ky_h24800_p5o200_dircd12k_h25_${V}_b512
pkill -f "[k]y_m3_halves.sh"
pkill -f "[k]y_runs.sh m3_2460"
pkill -f "[t]ag $TAG"
sleep 10
mapfile -t L < <(env -u PYTHONPATH WORK_ROOT=${WORK_ROOT:-/home/leonard/git/ellipse-recog/data/work} uv run python \
  scripts/aerial/ky_split.py $TAG 100 3)
echo "$(date +%T) remaining pieces: ${L[0]} | ${L[1]} | ${L[2]}"
caps=(2.5 2.5 1.0)
for i in 0 1 2; do
  [ -n "${L[$i]}" ] || continue
  KY_OMP=1 GPUGB=${caps[$i]} V=$V PIECES=${L[$i]} bash scripts/aerial/ky_runs.sh m3_2460 > "$O/m3_2460_${V}_$i.out" 2>&1 &
  sleep 30
done
wait
date
