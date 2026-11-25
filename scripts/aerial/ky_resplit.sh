#!/usr/bin/env bash
# Restart the M3 run at 2,460 km2 (variant V) on its remaining pieces in K processes with the allocator caps CAPS (GB;
# their sum within the agent's GPU total): first stop the processes of the variant that run now.
#   V=kbL_t12q4k K=3 CAPS="2.0 2.0 2.0" OUTDIR=<dir> bash scripts/aerial/ky_resplit.sh
set -uo pipefail
cd "$(dirname "$0")/../.."
V=${V:-kbL_t12q4k}
O=${OUTDIR:-/tmp}
K=${K:-3}
read -r -a caps <<< "${CAPS:-2.5 2.5 1.0}"
TAG=ky_h24800_p5o200_dircd12k_h25_${V}_b512
pkill -f "[k]y_m3_halves.sh"
pkill -f "[k]y_runs.sh m3_2460"
pkill -f "[t]ag $TAG"
sleep 10
mapfile -t L < <(env -u PYTHONPATH WORK_ROOT=${WORK_ROOT:-/home/leonard/git/ellipse-recog/data/work} uv run python \
  scripts/aerial/ky_split.py $TAG 100 $K)
echo "$(date +%T) remaining pieces in $K lists: ${L[*]}"
for ((i = 0; i < K; i++)); do
  [ -n "${L[$i]:-}" ] || continue
  KY_OMP=1 GPUGB=${caps[$i]} V=$V PIECES=${L[$i]} bash scripts/aerial/ky_runs.sh m3_2460 > "$O/m3_2460_${V}_$i.out" 2>&1 &
  sleep 30
done
wait
date
