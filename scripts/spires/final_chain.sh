#!/usr/bin/env bash
# Final design on Oxford Spires (docs/spires_final.md): map-only step and query runs, one GPU lock per job (lock of
# the main checkout, shared), then the run-time sample under the exclusive lock. Outputs in
# /media/leonard/T9/ellipse-recog/spires_final/. Usage: scripts/spires/final_chain.sh [timing]
set -euo pipefail
WT="$(cd "$(dirname "$0")/../.." && pwd)"
MAIN=/home/leonard/git/ellipse-recog
export WORK_ROOT=$MAIN/data/work SPIRES_ROOT=$MAIN/data/datasets/oxford_spires
PY=$MAIN/.venv/bin/python
LOCK=$MAIN/scripts/tools/gpu_lock.sh
MEM=$MAIN/scripts/tools/mem_run.sh
F="$WT/scripts/spires/final_spires.py"
run() { echo "== $(date +%T) $*"; $LOCK "$1" $MEM 16 env -u PYTHONPATH $PY "$F" "${@:2}" 2>&1 | { grep -v "map tuple selection\|^layout " || true; }; }
cd "$WT"
if [ "${1:-}" = timing ]; then
  run exclusive timing --n 150
  exit 0
fi
run shared prep
run shared mapstep --cloud sub
run shared mapstep --cloud sub --acc
run shared mapstep --cloud scan
for s in tune val; do
  run shared queries --split $s --cloud sub
  run shared queries --split $s --cloud sub --acc
  run shared queries --split $s --cloud scan
done
# Bodleian Library (opened site; scored once, after tuning and validation)
run shared queries --split bod --cloud sub
run shared queries --split bod --cloud sub --acc
run shared queries --split tune_on_bod --cloud sub
run shared queries --split tune_on_bod --cloud sub --acc
echo "== $(date +%T) done"
