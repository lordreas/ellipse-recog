#!/usr/bin/env bash
# Several vote jobs of the frozen descriptor variant on development flights in parallel under ONE shared GPU lock
# (agent "desc", docs/sat_desc.md section 8).
#   bash scripts/aerial/ds_dev_window.sh <seq>:<first>:<count> [...]
# job = the pieces ORDER[first : first + count] of the 2,460 km2 map (sc_r1_check.ORDER) for flight <seq>.
set -uo pipefail
cd "$(dirname "$0")/../.."
export WORK_ROOT=${WORK_ROOT:-/home/leonard/git/ellipse-recog/data/work}
LOCK=/home/leonard/git/ellipse-recog/scripts/tools/gpu_lock.sh
PY="env -u PYTHONPATH .venv/bin/python"
ALL=$($PY -c "import sys; sys.path.insert(0, 'scripts/aerial'); from sc_r1_check import ORDER; print(' '.join(map(str, ORDER)))")
read -r -a P <<< "$ALL"
INNER=""
for j in "$@"; do
  IFS=: read -r seq first count <<< "$j"
  PCS=$(IFS=,; echo "${P[*]:$first:$count}")
  INNER+="MEM=6 THREADS=2 bash scripts/aerial/ds_dev_runs.sh vote $seq $PCS $seq-$first & "
done
INNER+="wait"
echo "$(date +%T) waiting for the lock: $*"
$LOCK shared bash -c "$INNER"
echo "$(date +%T) done: $*"
