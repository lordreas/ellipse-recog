#!/usr/bin/env bash
# Round 3, S3 of the agent "desc": decision rules without a flight-specific control on the frozen 2,460 km2 runs
# (d12f8, 32-byte code) of AMtown01 tune, AMtown02 and AMvalley01. CPU only.
#   bash scripts/aerial/ds_r3_s3.sh
set -uo pipefail
cd "$(dirname "$0")/../.."
export WORK_ROOT=${WORK_ROOT:-/home/leonard/git/ellipse-recog/data/work}
L=$WORK_ROOT/demos/aerial/desc/logs
PY="scripts/tools/mem_run.sh 10 env -u PYTHONPATH OMP_NUM_THREADS=2 .venv/bin/python scripts/aerial/ds_r3.py"
GRID=ds-dev-AMtown02-d12f8                       # any run of the 2,460 km2 grid (piece boxes of the local rule)
for sr in AMtown01-tune:chk-tune-d12f8 AMtown02:AMtown02-d12f8 AMvalley01:AMvalley01-d12f8; do
  s=${sr%%:*}; r=${sr#*:}
  (
    $PY rescore --seq "$s" --run "$r" --code pca32 --tag $GRID --local
    $PY decide --seq "$s" --run "$r" --rule perq --dtag=-perq
    $PY decide --seq "$s" --run "$r-loc" --rule fixed --dtag=-fixed
    $PY decide --seq "$s" --run "$r-loc" --rule perq --dtag=-perq
  ) > "$L/r3-s3-$s.log" 2>&1 &
done
wait
grep -h "past:" "$L"/r3-s3-*.log | cut -c1-260
