#!/usr/bin/env bash
# Learned-retrieval baseline: the ONE held-out run (report part, 203 single images; approved by the user 2026-11-26),
# frozen as pre-registered in docs/sat_baseline_lr.md section 11. Stages in order; each stage is resumable.
#   scripts/aerial/lr_report.sh all > data/work/demos/aerial/baselines/lr/logs/report.log 2>&1
set -uo pipefail
cd "$(dirname "$0")/../.."
G=/home/leonard/git/ellipse-recog/scripts/tools/gpu_lock.sh
PY="scripts/tools/mem_run.sh 10 env -u PYTHONPATH uv run python"
VAR=megaloc_black_r24
RES=/home/leonard/git/ellipse-recog/data/work/demos/aerial/results
ST=/home/leonard/git/ellipse-recog/data/work/demos/aerial/baselines/lr/match/report_$VAR
step() { echo "== $1 $(date +%T)"; }
step describe
$G shared $PY scripts/aerial/lr_query.py describe --tag report --part report --nrot 24 --fills black \
  --check-frames $RES/ni-report-s0-both.csv || exit 1
step retrieve
$G shared $PY scripts/aerial/lr_query.py retrieve --tag report --pieces all --sub 24 --models megaloc || exit 1
step recall
$PY scripts/aerial/lr_query.py recall --tag report --sizes 100 || exit 1
step pairs
[ -f $ST/pairs_k300.npz ] || $PY scripts/aerial/lr_pairs.py --tag report --var $VAR --sizes 100 --K 300 --name k300 \
  || exit 1
step match
while [ ! -f $ST/lg_k300.npz ]; do    # SuperPoint + LightGlue, 25 minutes per GPU job (exit 3 = time limit, resume)
  $G shared $PY scripts/aerial/lr_match_lg.py $ST/pairs_k300.npz $ST/lg_k300.npz --nrot 4; rc=$?
  [ $rc -eq 0 ] && break
  [ $rc -eq 3 ] || { echo "matcher failed: $rc"; exit $rc; }
  echo "resume $(date +%T)"
done
step eval
$PY scripts/aerial/lr_eval.py --tag report --var $VAR --matcher lg --sizes 100 --Ks 20,50,100,300 \
  --frozen $RES/lr-report-thresholds.json || exit 1
step done
