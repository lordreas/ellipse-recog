#!/usr/bin/env bash
# A piece-run step of ky_runs.sh on its remaining pieces in K processes (agent "key"; the step must take PIECES):
#   STEP=t12q4k_b2048_625 TAG=ky_h12500_p5_dircd12k_h25_kbL_t12q4k_b2048 N=25 K=3 CAPS="3.0 3.0 3.0" OUTDIR=<dir> \
#       bash scripts/aerial/ky_par.sh
set -uo pipefail
cd "$(dirname "$0")/../.."
O=${OUTDIR:-/tmp}
K=${K:-3}
read -r -a caps <<< "${CAPS:-2.5 2.5 1.0}"
mapfile -t L < <(env -u PYTHONPATH WORK_ROOT=${WORK_ROOT:-/home/leonard/git/ellipse-recog/data/work} uv run python \
  scripts/aerial/ky_split.py "$TAG" "$N" "$K")
echo "$(date +%T) $STEP: remaining pieces in $K lists: ${L[*]}"
for ((i = 0; i < K; i++)); do
  [ -n "${L[$i]:-}" ] || continue
  KY_OMP=1 GPUGB=${caps[$i]} PIECES=${L[$i]} bash scripts/aerial/ky_runs.sh "$STEP" > "$O/${STEP}_$i.out" 2>&1 &
  sleep 30
done
wait
date
