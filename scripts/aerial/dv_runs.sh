#!/usr/bin/env bash
# Development flights (agent "devrun", docs/aerial_dev.md): every run of this round. Steps:
#   bash scripts/aerial/dv_runs.sh idengine            # engine identity check: 3 AMtown01 tune queries, 3 pieces
#   bash scripts/aerial/dv_runs.sh frontend <seq>      # front-end caches (dv_frontend.py)
#   bash scripts/aerial/dv_runs.sh offset <seq>        # ORACLE evaluation offset (dv_offset.py)
#   bash scripts/aerial/dv_runs.sh engine <seq>        # engine run, NPROC processes on disjoint pieces, then one pass
#   bash scripts/aerial/dv_runs.sh chain <seq>         # lists, second check, re-scored lists, decision (dv_chain.py)
#   bash scripts/aerial/dv_runs.sh lr <seq>            # learned baseline, frozen (dv_lr.py)
# Logs: data/work/demos/aerial_dev/logs/.
set -uo pipefail
cd "$(dirname "$0")/../.."
export WORK_ROOT=${WORK_ROOT:-/home/leonard/git/ellipse-recog/data/work}
export BOREAS_ROOT=${BOREAS_ROOT:-/home/leonard/git/ellipse-recog/data/boreas}
LOCK=/home/leonard/git/ellipse-recog/scripts/tools/gpu_lock.sh
L=$WORK_ROOT/demos/aerial_dev/logs
mkdir -p "$L"
NPROC=${NPROC:-3}                                     # 3 processes: each GPU job under 30 minutes
PY="env -u PYTHONPATH OMP_NUM_THREADS=2 nice -n 10 uv run python"
M="scripts/tools/mem_run.sh 10 env -u PYTHONPATH OMP_NUM_THREADS=1 nice -n 10 uv run python"

job() {   # <log name> <dv_run args...>: one engine process under the shared GPU lock; repeated after an out-of-memory stop
  local name=$1; shift
  local tl="$L/$name.try$BASHPID.log"
  for try in $(seq 1 10); do
    echo "$(date '+%F %T') start dv_run.py $* (try $try)" >> "$L/$name.log"
    if $LOCK shared scripts/tools/mem_run.sh 10 $PY scripts/aerial/dv_run.py "$@" > "$tl" 2>&1; then
      cat "$tl" >> "$L/$name.log"; rm -f "$tl"; echo "$(date '+%F %T') done" >> "$L/$name.log"; return 0
    fi
    cat "$tl" >> "$L/$name.log"
    echo "$(date '+%F %T') FAILED $name try $try: $*" >> "$L/repeats.log"
    grep -qi "out of memory\|OutOfMemory\|ALLOC_FAILED" "$tl" || { rm -f "$tl"; return 1; }
    sleep 60
  done
  rm -f "$tl"
  return 1
}

case "${1:-}" in
  idengine)
    job idengine --seq AMtown01-tune --tag dvchk_t12 --limit 3 --pieces 44,45,0
    $M scripts/aerial/dv_chain.py idcheck --seq AMtown01-tune --tag dvchk_t12 \
      --stored ky_h24800_p5o200_dircd12k_h25_kbL_t12q4k_b512 2>&1 | tee "$L/idengine_check.log" ;;
  frontend)
    S=${2:?seq}
    scripts/tools/mem_run.sh 8 env -u PYTHONPATH nice -n 10 uv run python scripts/aerial/dv_frontend.py "$S" \
      --workers 4 > "$L/frontend_$S.log" 2>&1 ;;
  offset)
    S=${2:?seq}
    $M scripts/aerial/dv_offset.py "$S" > "$L/offset_$S.log" 2>&1 ;;
  engine)
    S=${2:?seq}
    T=dv_${S}_t12
    pids=()
    for i in $(seq 0 $((NPROC - 1))); do
      job "engine_$S" --seq "$S" --tag "$T" --pieces "$(seq -s, "$i" "$NPROC" 99)" &
      pids+=($!)
      sleep 20
    done
    wait "${pids[@]}"
    job "engine_$S" --seq "$S" --tag "$T"            # pieces of a stopped process; the query table
    echo "$(date '+%F %T') engine run done $T" >> "$L/batch.log" ;;
  chain)
    S=${2:?seq}
    $M scripts/aerial/dv_chain.py all --seq "$S" --tag "dv_${S}_t12" --run "dv-$S-t12" > "$L/chain_$S.log" 2>&1
    echo "$(date '+%F %T') chain done $S" >> "$L/batch.log" ;;
  lrcheck)             # baseline identity check: descriptors, lists and recall of the AMtown01 tune queries
    P="scripts/tools/mem_run.sh 10 env -u PYTHONPATH nice -n 10 uv run python"
    { $LOCK shared $P scripts/aerial/dv_lr.py describe AMtown01-tune && \
      $LOCK shared $P scripts/aerial/dv_lr.py retrieve AMtown01-tune && \
      $P scripts/aerial/dv_lr.py recall AMtown01-tune && \
      $P scripts/aerial/dv_lrcheck.py; } > "$L/lrcheck.log" 2>&1 ;;
  lrdb)                # MegaLoc tile database of another map: lrdb <area> [half]
    A=${2:?area}; H=${3:-}
    $LOCK shared scripts/tools/mem_run.sh 10 $PY scripts/aerial/lr_build.py --area "$A" ${H:+--area-half $H} \
      --pieces all --models megaloc > "$L/lrdb_$A.log" 2>&1 ;;
  diag)                # ORACLE: corners found again at the true pose (dv_diag.py), every flight given
    shift
    scripts/tools/mem_run.sh 8 env -u PYTHONPATH OMP_NUM_THREADS=1 nice -n 10 uv run python scripts/aerial/dv_diag.py \
      "$@" > "$L/diag_corners.log" 2>&1 ;;
  relief)              # ORACLE, post hoc: found again by distance from the nadir point and by a scale factor
    shift
    scripts/tools/mem_run.sh 8 env -u PYTHONPATH OMP_NUM_THREADS=1 nice -n 10 uv run python scripts/aerial/dv_relief.py \
      "$@" > "$L/relief.log" 2>&1 ;;
  table)
    shift
    env -u PYTHONPATH uv run python scripts/aerial/dv_table.py "$@" --fig 2>&1 | tee "$L/table.log" ;;
  lr)
    S=${2:?seq}
    bash scripts/aerial/dv_lr.sh "$S" > "$L/lr_$S.log" 2>&1
    echo "$(date '+%F %T') baseline done $S" >> "$L/batch.log" ;;
  *) echo "step: idengine | frontend | offset | engine | chain | lr <seq>"; exit 2 ;;
esac
