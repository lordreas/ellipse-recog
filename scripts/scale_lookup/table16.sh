#!/usr/bin/env bash
# 16-bit table form with the exact test near the radius (docs/scale_lookup.md section 14), development queries only.
#   table16.sh runs    identity runs (shared lock, one process per set and step): x16 against the stored f32 / none
#                      runs; references f32 and none where missing; counting form x16c (400 queries)
#   table16.sh runs8 / timing8: the same for the 8-bit form x8
#   table16.sh timing  full chain (scripts/runtime/scale_chain.py, GPU front-end, speed options): f32, x16, none;
#                      one exclusive lock request per set and step
set -uo pipefail
here="$(cd "$(dirname "$0")" && pwd)"
repo="$(cd "$here/../.." && pwd)"
main="${MAIN_CHECKOUT:-/home/leonard/git/ellipse-recog}"
export WORK_ROOT="$main/data/work"
OUT="$main/data/work/demos/scale_lookup"
logs="$OUT/logs"
cd "$repo"
V=member=65536+ccap=256
L="/home/leonard/git/ellipse-recog/scripts/tools/gpu_lock.sh"
M="/home/leonard/git/ellipse-recog/scripts/tools/mem_run.sh"
bench() {   # lock, log name, bench arguments...
  local lock="$1" name="$2"; shift 2
  echo "$(date '+%F %T') start $name" >> "$logs/table16.log"
  $M 10 env -u PYTHONPATH OMP_NUM_THREADS=4 taskset -c 0-4 $L "$lock" uv run python -u scripts/scale_lookup/bench.py \
    "$@" --gpu-gb 10 >> "$logs/t16_$name.log" 2>&1
  local rc=$?
  echo "$(date '+%F %T') end $name: rc $rc" >> "$logs/table16.log"
}
one() {     # qset step tag fmt [limit]: one run unless its file exists
  local q="$1" st="$2" tag="$3" fmt="$4" lim="${5:-0}"
  [ -f "$OUT/runs/$q/$st/$V$tag.jsonl" ] && return
  bench shared "${q}_${st}$tag" run --qset "$q" --step "$st" --variants "$V" --tag "$tag" --limit "$lim" \
    --lookup "inplace:fmt=$fmt,sub=1,quota=256"
}
if [ "$1" = runs ]; then
  [ -f "$OUT/maps/joint/ours_u_n0526_jm300/map/.built" ] || bench shared joint_n0526_jm300 joint --qset n0526 --steps jm300
  for st in own 100 x100; do one k13 "$st" _x16 x16; done
  for st in own 100 jm300 x100 tj1000; do one n0526 "$st" _x16 x16; done
  for st in jm300 tj1000; do one n0526 "$st" _q256 f32; one n0526 "$st" _fin none; done
  for st in 100 jm300 tj1000; do one n0526 "$st" _x16c x16c 400; done
  one k13 100 _x16c x16c 400
elif [ "$1" = runs8 ]; then                    # the 8-bit form (section 14.6)
  for st in own 100 x100; do one k13 "$st" _x8 x8; done
  for st in own 100 jm300 x100 tj1000; do one n0526 "$st" _x8 x8; done
  for st in own 100; do one k13 "$st" _x8c x8c 400; done
  for st in own 100 jm300 tj1000; do one n0526 "$st" _x8c x8c 400; done
  one k13 own _x16c x16c 400; one n0526 own _x16c x16c 400
elif [ "$1" = timing8 ]; then
  for qs_st in "k13 own" "k13 100" "n0526 own" "n0526 100" "n0526 jm300" "n0526 tj1000"; do
    set -- $qs_st
    echo "$(date '+%F %T') start chain8 $1 $2" >> "$logs/table16.log"
    $L exclusive $M 10 env -u PYTHONPATH OMP_NUM_THREADS=4 uv run python -u scripts/runtime/scale_chain.py --qset $1 \
      --step $2 --form x8 --out $OUT/chain16 >> "$logs/t16_chain8_$1_$2.log" 2>&1
    rc=$?
    echo "$(date '+%F %T') end chain8 $1 $2: rc $rc" >> "$logs/table16.log"
  done
elif [ "$1" = timing ]; then
  for qs_st in "k13 own" "k13 100" "n0526 own" "n0526 100" "n0526 jm300" "n0526 tj1000"; do
    set -- $qs_st
    echo "$(date '+%F %T') start chain $1 $2" >> "$logs/table16.log"
    $L exclusive $M 10 env -u PYTHONPATH OMP_NUM_THREADS=4 bash -c "for f in f32 x16 none; do uv run python -u \
      scripts/runtime/scale_chain.py --qset $1 --step $2 --form \$f --out $OUT/chain16; done" \
      >> "$logs/t16_chain_$1_$2.log" 2>&1
    rc=$?
    echo "$(date '+%F %T') end chain $1 $2: rc $rc" >> "$logs/table16.log"
  done
fi
