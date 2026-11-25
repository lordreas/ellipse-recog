#!/usr/bin/env bash
# The scale calibration test of the lead (2026-11-25 01:40; tune only, 625 km2, the reference triple setting):
# (a) the triples (k3-fit = pc-tune-B12.5km-P5-dircd12k-h25 through the k-tuple front) with the query scale x 0.97;
# (b) the scale-free triple with a narrow prior range 0.92-1.04 and slices of 3% (stride 1.5%), similarity refit.
# Controls by omission in the same runs.   bash scripts/aerial/tk_scale625.sh <pid to wait for>
set -uo pipefail
cd "$(dirname "$0")/../.."
export WORK_ROOT=${WORK_ROOT:-/home/leonard/git/ellipse-recog/data/work}
L=$WORK_ROOT/demos/aerial/tk_logs
[ $# -ge 1 ] && tail --pid="$1" -f /dev/null
T=tk_h12500_p5_k3-fit-qs0p97
SLOT=f GPU_GB=2 bash scripts/aerial/tk_job.sh "$T" --form k3-fit --half 12500 --qscale 0.97
SLOT=f GPU_GB=2 bash scripts/aerial/tk_job.sh "$T" --form k3-fit --half 12500 --qscale 0.97
bash scripts/aerial/tk_eval.sh "$T" tk-tune-B12.5km-P5-k3-fit-qs0.97 >> "$L/eval_$T.log" 2>&1 &
echo "$(date +%T) run done 625 k3-fit qscale 0.97" >> "$L/batch.log"
T=tk_h12500_p5_k3f-rel012-r0p06-narrow
SLOT=f GPU_GB=2.5 bash scripts/aerial/tk_job.sh "$T" --form k3f-rel012-r0.06 --half 12500 --srange 0.92 1.04 --swidth 0.03
SLOT=f GPU_GB=2.5 bash scripts/aerial/tk_job.sh "$T" --form k3f-rel012-r0.06 --half 12500 --srange 0.92 1.04 --swidth 0.03
bash scripts/aerial/tk_eval.sh "$T" tk-tune-B12.5km-P5-k3f-rel012-r0.06-narrow >> "$L/eval_$T.log" 2>&1
echo "$(date +%T) run done 625 k3f narrow" >> "$L/batch.log"
wait
