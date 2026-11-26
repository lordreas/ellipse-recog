#!/usr/bin/env bash
# The learned baseline on one development flight, frozen (dv_lr.py; the stages of lr_report.sh). Resumable.
#   bash scripts/aerial/dv_lr.sh <seq>
set -uo pipefail
cd "$(dirname "$0")/../.."
S=${1:?seq}
G=/home/leonard/git/ellipse-recog/scripts/tools/gpu_lock.sh
PY="scripts/tools/mem_run.sh 10 env -u PYTHONPATH nice -n 10 uv run python"
ST=${WORK_ROOT:-/home/leonard/git/ellipse-recog/data/work}/demos/aerial_dev/baselines/lr/match/${S}_megaloc_black_r24
step() { echo "== $1 $(date '+%F %T')"; }
step describe
[ -f "$(dirname "$ST")/../q/$S/meta.json" ] || $G shared $PY scripts/aerial/dv_lr.py describe "$S" || exit 1
step retrieve
$G shared $PY scripts/aerial/dv_lr.py retrieve "$S" || exit 1
step recall
$PY scripts/aerial/dv_lr.py recall "$S" || exit 1
step pairs
$PY scripts/aerial/dv_lr.py pairs "$S" || exit 1
step match
while [ ! -f "$ST/lg_k300.npz" ]; do        # SuperPoint + LightGlue, 25 minutes per GPU job (exit 3 = time limit)
  $G shared $PY scripts/aerial/dv_lr.py match "$S"; rc=$?
  [ $rc -eq 0 ] && break
  [ $rc -eq 3 ] || { echo "matcher failed: $rc"; exit $rc; }
  echo "resume $(date +%T)"
done
step eval
$PY scripts/aerial/dv_lr.py eval "$S" || exit 1
step done
