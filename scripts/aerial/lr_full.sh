#!/usr/bin/env bash
# Learned-retrieval baseline on the full map (after lr_build_all.sh): retrieval, recall, pairs, matching, evaluation.
#   scripts/aerial/lr_full.sh <stage> > data/work/demos/aerial/baselines/lr/logs/full_<stage>.log 2>&1
# Stages: retrieve [pieces] | pairs NAME SIZES K | roma NAME | lg NAME | eval
# (run here: pairs k20a 1,4,9 20; pairs k20b 1,4,9,16,25,49,100 20; pairs k100 ... 100; roma / lg of each batch)
# Matching jobs stop after 25 minutes (exit 3) and are started again under the shared GPU lock until done.
set -uo pipefail
cd "$(dirname "$0")/../.."
G=/home/leonard/git/ellipse-recog/scripts/tools/gpu_lock.sh
PY="scripts/tools/mem_run.sh 10 env -u PYTHONPATH uv run python"
ROMA=/home/leonard/git/ellipse-recog/data/work/envs/romav2/.venv/bin/python
VAR=megaloc_black_r24
ST=data/work/demos/aerial/baselines/lr/match/full_$VAR
ST=/home/leonard/git/ellipse-recog/$ST
loop() {      # run a matcher until it exits 0 (3 = time limit, run again)
  while true; do
    "$G" shared "$@"; rc=$?
    [ $rc -eq 0 ] && return 0
    [ $rc -eq 3 ] || { echo "failed: $rc"; exit $rc; }
    echo "resume $(date +%T)"
  done
}
case "$1" in
  retrieve)
    $G shared $PY scripts/aerial/lr_query.py retrieve --tag full --pieces "${2:-all}" --sub 24 ;;
  recall)   $PY scripts/aerial/lr_query.py recall --tag full ;;
  pairs)    $PY scripts/aerial/lr_pairs.py --tag full --var $VAR --sizes "$3" --K "$4" --name "$2" ;;
  roma)     loop scripts/tools/mem_run.sh 8 $ROMA -I scripts/aerial/lr_match.py $ST/pairs_$2.npz $ST/out_$2.npz ;;
  lg)       loop $PY scripts/aerial/lr_match_lg.py $ST/pairs_$2.npz $ST/lg_$2.npz --nrot 4 ;;
  chain)    # chain roma|lg B1 B2 ...: the batches one after the other, a log per batch
    m="$2"; shift 2
    for b in "$@"; do
      "$0" "$m" "$b" > "/home/leonard/git/ellipse-recog/data/work/demos/aerial/baselines/lr/logs/full_${m}_${b}.log" 2>&1 \
        || exit 1
    done ;;
  eval)
    $PY scripts/aerial/lr_eval.py --tag full --var $VAR --sizes 1,4,9,16,25,49,100 --Ks 1,5,20,100
    $PY scripts/aerial/lr_eval.py --tag full --var $VAR --matcher lg --sizes 1,4,9,16,25,49,100 --Ks 1,5,20,100 ;;
  *) echo "unknown stage $1"; exit 2 ;;
esac
echo "stage $* done $(date +%T)"
