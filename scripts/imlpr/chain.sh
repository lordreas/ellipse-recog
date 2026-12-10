#!/usr/bin/env bash
# ImLPR jobs, one after the other (docs/baseline_imlpr.md). Descriptor jobs hold the shared GPU lock for at most 12
# minutes each and continue where the last piece stopped; every Python process under mem_run.sh (10 GB), 5 threads
# (4 image workers of one thread and the network process).
#   scripts/imlpr/chain.sh weights            fetch the checkpoint; retried once per hour, at most RETRIES times
#   scripts/imlpr/chain.sh desc <data> <seq,seq> [variant]   descriptors (describe.py), all pieces
#   scripts/imlpr/chain.sh rows <rows.py args...>              result rows (rows.py, GPU search), shared lock
# Several steps in one call: chain.sh steps "weights" "desc mulran DCC01,DCC02,DCC03" ...
set -uo pipefail
here="$(cd "$(dirname "$0")" && pwd)"
main=/home/leonard/git/ellipse-recog
logd="$main/data/work/demos/imlpr/logs"; mkdir -p "$logd"
log() { echo "$(date '+%F %T') $*" | tee -a "$logd/chain.log"; }
E=(env -u PYTHONPATH WORK_ROOT=$main/data/work BOREAS_ROOT=$main/data/boreas)
PY_IMLPR="$main/data/work/envs/imlpr/venv/bin/python"
PY_MAIN="$here/../../.venv/bin/python"; [ -x "$PY_MAIN" ] || PY_MAIN="$main/.venv/bin/python"

weights() {
  local n=0
  until "$here/setup.sh" weights >> "$logd/weights.log" 2>&1; do
    n=$((n + 1)); log "checkpoint refused (attempt $n)"
    [ "$n" -ge "${RETRIES:-8}" ] && { log "checkpoint: giving up after $n attempts"; return 4; }
    sleep 3600
  done
  log "checkpoint there: $(sha256sum "$main/data/work/envs/imlpr/weights/ImLPR_default.pth")"
}

desc() {   # data seqs [variant]
  local data="$1" seqs="$2" var="${3:-}" rc=3 piece=0
  while [ "$rc" -eq 3 ]; do
    piece=$((piece + 1))
    "$main/scripts/tools/gpu_lock.sh" shared "$main/scripts/tools/mem_run.sh" 10 "${E[@]}" OMP_NUM_THREADS=1 \
      nice -n 10 "$PY_IMLPR" -I "$here/describe.py" run --data "$data" --seqs "$seqs" --variant "$var" --minutes 12 \
      >> "$logd/desc_${data}${var:+_$var}.log" 2>&1
    rc=$?
    log "desc $data $seqs ${var:-raw} piece $piece exit $rc"
  done
  return "$rc"
}

rows() {
  "$main/scripts/tools/gpu_lock.sh" shared "$main/scripts/tools/mem_run.sh" 10 "${E[@]}" OMP_NUM_THREADS=4 \
    "$PY_MAIN" "$here/rows.py" "$@" >> "$logd/rows.log" 2>&1
  local rc=$?; log "rows $* exit $rc"; return "$rc"
}

case "$1" in
  weights) weights ;;
  desc) shift; desc "$@" ;;
  rows) shift; rows "$@" ;;
  steps) shift
    for s in "$@"; do
      # shellcheck disable=SC2086
      set -- $s; fn="$1"; shift
      "$fn" "$@" || { log "step '$s' failed: stop"; exit 1; }
    done
    log "steps done" ;;
  *) echo "usage: chain.sh weights|desc|rows|steps" >&2; exit 2 ;;
esac
