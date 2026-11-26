#!/usr/bin/env bash
# Evaluation chain of a D4 vote run (agent "desc"): merged lists on nested maps (ds_eval.py), then the descriptor
# count of the lists (ds_rescore.py; at P = 100 with the control and the decision, ds_rs_runs.sh).
#   bash scripts/aerial/ds_d4_chain.sh <tag> <P> [<keep>]
set -uo pipefail
cd "$(dirname "$0")/../.."
export WORK_ROOT=${WORK_ROOT:-/home/leonard/git/ellipse-recog/data/work}
PY="env -u PYTHONPATH OMP_NUM_THREADS=2 .venv/bin/python"
TAG=$1; P=$2; K=${3:-32}
scripts/tools/mem_run.sh 8 $PY scripts/aerial/ds_eval.py --tag "$TAG" --P "$P" --write
if [ "$P" = 100 ]; then
  bash scripts/aerial/ds_rs_runs.sh "ds-hyp1000-$TAG-P$P" "$K" "ds-rs-$TAG-P$P-k$K" 2>&1 | grep -E "stored|tail_geo|tail_desc|halves|all past|all both"
else
  scripts/tools/mem_run.sh 8 $PY scripts/aerial/ds_rescore.py --list "ds-hyp1000-$TAG-P$P" --keep "$K" | tail -n 4
fi
