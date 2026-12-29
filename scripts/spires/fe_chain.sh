#!/usr/bin/env bash
# Front-end study on Oxford Spires: build, map-only step, tuning queries and scoring of candidates of fe_run.py, one
# shared GPU lock (main checkout) per job. Usage: scripts/spires/fe_chain.sh <split> <candidate> [<candidate> ...]
set -euo pipefail
WT="$(cd "$(dirname "$0")/../.." && pwd)"
MAIN=/home/leonard/git/ellipse-recog
export WORK_ROOT=$MAIN/data/work SPIRES_ROOT=$MAIN/data/datasets/oxford_spires
PY=$MAIN/.venv/bin/python
LOCK=$MAIN/scripts/tools/gpu_lock.sh
MEM=$MAIN/scripts/tools/mem_run.sh
F="$WT/scripts/spires/fe_run.py"
flt() { grep -v "map tuple selection\|^layout " || true; }
split="$1"; shift
cd "$WT"
for c in "$@"; do
  echo "== $(date +%T) $c build"
  $MEM 12 env -u PYTHONPATH $PY "$F" build --cand "$c" 2>&1 | flt
  echo "== $(date +%T) $c mapstep"
  $LOCK shared $MEM 16 env -u PYTHONPATH $PY "$F" mapstep --cand "$c" 2>&1 | flt
  echo "== $(date +%T) $c queries $split"
  $LOCK shared $MEM 16 env -u PYTHONPATH $PY "$F" queries --cand "$c" --split "$split" 2>&1 | flt
  echo "== $(date +%T) $c eval $split"
  $MEM 12 env -u PYTHONPATH $PY "$F" eval --cand "$c" --split "$split" --short 2>&1 | flt
done
echo "== $(date +%T) done"
