#!/usr/bin/env bash
# Round 3 of the agent "desc" (docs/sat_desc.md section 10).
#   bash scripts/aerial/ds_r3_runs.sh density <seq> [...]   # S1, ORACLE evidence against the density (GPU, shared lock)
set -uo pipefail
cd "$(dirname "$0")/../.."
export WORK_ROOT=${WORK_ROOT:-/home/leonard/git/ellipse-recog/data/work}
LOCK=/home/leonard/git/ellipse-recog/scripts/tools/gpu_lock.sh
L=$WORK_ROOT/demos/aerial/desc/logs
PY="env -u PYTHONPATH OMP_NUM_THREADS=2 .venv/bin/python"
case "$1" in
  density)
    shift
    for s in "$@"; do
      $LOCK shared scripts/tools/mem_run.sh 10 $PY scripts/aerial/ds_r3_density.py --seq "$s" > "$L/r3-density-$s.log" 2>&1
      tail -n 2 "$L/r3-density-$s.log"
    done ;;
esac
# front <det> <half_km> [J]: map front-end of a dense detector over the square box (CPU, J processes of 3 GB)
if [ "$1" = front ]; then
  det=$2; hk=$3; J=${4:-6}
  for k in $(seq 0 $((J - 1))); do
    scripts/tools/mem_run.sh 3 env -u PYTHONPATH OMP_NUM_THREADS=1 .venv/bin/python scripts/aerial/ds_r3_tool.py front \
      --half-km "$hk" --detectors "$det" --shard "$k/$J" > "$L/r3-front-$det-$hk-$k.log" 2>&1 &
  done
  wait
  tail -q -n 1 "$L"/r3-front-$det-$hk-*.log
fi
