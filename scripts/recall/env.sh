#!/usr/bin/env bash
# Common environment of the recall-study jobs: worktree sources, main checkout interpreter, shared GPU lock, 12 GB.
W="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
export PYTHONPATH="$W/src" OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 NUMBA_NUM_THREADS=4
export WORK_ROOT=/home/leonard/git/ellipse-recog/data/work
M=/home/leonard/git/ellipse-recog
PY=$M/.venv/bin/python
rc() { "$M/scripts/tools/gpu_lock.sh" shared "$M/scripts/tools/mem_run.sh" 12 env -u PYTHONPATH PYTHONPATH="$W/src" "$PY" "$W/scripts/recall/rec.py" "$@"; }
