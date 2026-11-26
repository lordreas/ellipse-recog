#!/usr/bin/env bash
# D2 runs of the agent "desc" (docs/sat_desc.md), TUNE part only.
#   bash scripts/aerial/ds_d2_runs.sh gpu      # chunk map side, all models (GPU, shared lock)
#   bash scripts/aerial/ds_d2_runs.sh cpu      # raster map side, SuperPoint at 0.5 / 0.75 / 1.0 m (processor)
#   bash scripts/aerial/ds_d2_runs.sh eval     # tables
set -uo pipefail
cd "$(dirname "$0")/../.."
export WORK_ROOT=${WORK_ROOT:-/home/leonard/git/ellipse-recog/data/work}
LOCK=/home/leonard/git/ellipse-recog/scripts/tools/gpu_lock.sh
L=$WORK_ROOT/demos/aerial/desc/logs
mkdir -p "$L"
PY="env -u PYTHONPATH .venv/bin/python"
case "$1" in
  gpu)
    $LOCK shared scripts/tools/mem_run.sh 10 $PY scripts/aerial/ds_d2.py \
      --models sp25 sp50 dS50 mlf50 ml50 dB50 dS25 mlf25 > "$L/d2.log" 2>&1 ;;
  cpu)
    for m in ${MODELS:-sp50 sp100 sp75}; do
      DS_DEVICE=cpu OMP_NUM_THREADS=${THREADS:-4} scripts/tools/mem_run.sh 8 $PY scripts/aerial/ds_d2.py --models "$m" \
        --map-raster --batch 12 > "$L/d2r_$m.log" 2>&1 &
    done
    wait ;;
  eval)
    $PY scripts/aerial/ds_d2_eval.py --models sp25 sp50 dS50 mlf50 ml50 dB50 dS25 mlf25 sp50r sp75r sp100r \
      > "$L/d2eval.log" 2>&1 ;;
esac
