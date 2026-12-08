#!/usr/bin/env bash
# Engine runs of the selectors on the validation sets of the size bench (docs/selector.md; development data only).
#   runs.sh runs  "<sel tokens, comma-separated, e.g. sel=span,sel=rare>"   1,000 queries, budgets 1,024 and 512,
#                                                                       steps own, 100 km, 300 km (n0526), x100
#   runs.sh null  "<sel tokens>"                                        rule-A statistics of the own maps, same variant
#   runs.sh time  "<sel tokens>"                                        400 queries, exclusive GPU lock, own and 100 km
# Variant of all runs: the finer index, 256 entries per sub-cell (member=65536+ccap=256, lookup inplace:fmt=f32,sub=1;
# 300 km: fmt=none, the same answers in less GPU memory).
set -uo pipefail
here="$(cd "$(dirname "$0")" && pwd)"
repo="$(cd "$here/../.." && pwd)"
main="${MAIN_CHECKOUT:-/home/leonard/git/ellipse-recog}"
export WORK_ROOT="$main/data/work"
export SL_LINK_ROOT="$main/data/work/demos/selector/maps/link"
sel_out="$main/data/work/demos/selector"
logs="$sel_out/logs"
mkdir -p "$logs"
cd "$repo"
BASE=member=65536+ccap=256
variants() {   # all variants of the tokens at both budgets
  local out=() t
  IFS=',' read -ra toks <<< "$1"
  for t in "${toks[@]}"; do
    if [ "$t" = off ]; then out+=("$BASE" "$BASE+qcap=512"); else out+=("$BASE+$t" "$BASE+$t+qcap=512"); fi
  done
  (IFS=','; echo "${out[*]}")
}
job() {   # lock mode, log name, bench arguments...
  local mode="$1" name="$2"; shift 2
  echo "$(date '+%F %T') start $name" >> "$logs/runs.log"
  "$main/scripts/tools/mem_run.sh" 10 env -u PYTHONPATH OMP_NUM_THREADS=4 \
    "$main/scripts/tools/gpu_lock.sh" "$mode" uv run python -u scripts/scale_lookup/bench.py "$@" --gpu-gb 9 \
    >> "$logs/$name.log" 2>&1
  echo "$(date '+%F %T') end $name: exit $?" >> "$logs/runs.log"
}
F32=inplace:fmt=f32,sub=1
NONE=inplace:fmt=none,sub=1
cmd="$1"; V="$(variants "$2")"; tag="${3:-}"
case "$cmd" in
  runs)
    for st in own 100 x100; do job shared "k13_$st$tag" run --qset k13 --step $st --variants "$V" --lookup $F32 --runs "$sel_out/runs"; done
    for st in own 100 x100; do job shared "n0526_$st$tag" run --qset n0526 --step $st --variants "$V" --lookup $F32 --runs "$sel_out/runs"; done
    job shared "n0526_m300$tag" run --qset n0526 --step m300 --variants "$V" --lookup $NONE --runs "$sel_out/runs" ;;
  null)
    IFS=',' read -ra vv <<< "$V"
    for q in k13 n0526; do for v in "${vv[@]}"; do
      job shared "null_${q}$tag" nullstat --qset $q --design sub256 --null-variant "$v" --null-out "$sel_out/null"
    done; done ;;
  time)
    for q in k13 n0526; do for st in own 100; do
      job exclusive "time_${q}_$st$tag" run --qset $q --step $st --variants "$V" --lookup $F32 --runs "$sel_out/runs" --limit 400 --tag _ex
    done; done ;;
esac
