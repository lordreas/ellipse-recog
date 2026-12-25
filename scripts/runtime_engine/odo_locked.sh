#!/usr/bin/env bash
# Locked check of the chosen cheaper odometry (docs/runtime_engine.md section 5), run once after the choice was frozen
# in scripts/runtime_engine/odo_choice.json: the variant on the 4 drives of the loop 2024-12-04 (three chains of one
# thread), bad windows, then the accumulated query with its windows on every query of the route (frozen engine, map
# and rule: the code of the main checkout, as the A rows of docs/odo_fix.md section 5).
set -u
V="$1"
W="$(cd "$(dirname "$0")/../.." && pwd)"
M=/home/leonard/git/ellipse-recog
R=/media/leonard/T9/ellipse-recog/runtime_engine
export ODO_THREADS=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
L1204="2024-12-04-11-56 2024-12-04-12-08 2024-12-04-12-19 2024-12-04-12-34"
py() { "$M/scripts/tools/mem_run.sh" 2.5 env -u PYTHONPATH PYTHONPATH="$W/src" RTE_OUT="$R/odo_locked" "$M/.venv/bin/python" "$W/scripts/runtime_engine/odo_var.py" run "$@"; }
( py rt 2024-12-04-11-56 --variants "$V"; py rt 2024-12-04-12-34 --variants "$V" ) &
py rt 2024-12-04-12-08 --variants "$V" &
py rt 2024-12-04-12-19 --variants "$V" &
wait
mkdir -p "$R/odo_fix_out/$V"
for q in $L1204; do ln -sf "$R/odo_locked/rt/$q/rel_$V.npy" "$R/odo_fix_out/$V/rel_$q.npy"; done
cd "$M"
export OMP_NUM_THREADS=3
ODO_FIX_OUT="$R/odo_fix_out" "$M/scripts/tools/gpu_lock.sh" shared "$M/scripts/tools/mem_run.sh" 7 env -u PYTHONPATH \
  "$M/.venv/bin/python" scripts/odo_fix/evaluate.py acc l1204 "$V" $L1204
echo LOCKED DONE
