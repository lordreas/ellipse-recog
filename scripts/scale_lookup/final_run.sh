#!/usr/bin/env bash
# Map-size run of the final design (docs/scale_lookup.md section 13): sub-cell quota table of 256 per sub-cell, rule A
# with own-map statistics of the same engine variant. Group dev: k13, n0526 on the bench's maps; group test: the three
# plan keys of plan_1000.json (joint maps built from the plan's parts), run once.
#   final_run.sh dev|null|joint|test [steps of the joint maps, e.g. j10,j30,j100,j316] [test sets, comma]
set -uo pipefail
here="$(cd "$(dirname "$0")" && pwd)"
repo="$(cd "$here/../.." && pwd)"
main="${MAIN_CHECKOUT:-/home/leonard/git/ellipse-recog}"
export WORK_ROOT="$main/data/work"
logs="$main/data/work/demos/scale_lookup/logs"
cd "$repo"
FORM="${FORM:-inplace:fmt=none,sub=1,quota=256}"
V=member=65536+ccap=256
run() {   # lock, log name, bench arguments...
  local lock="$1" name="$2"; shift 2
  echo "$(date '+%F %T') start $name" >> "$logs/final.log"
  /home/leonard/git/ellipse-recog/scripts/tools/mem_run.sh 10 env -u PYTHONPATH OMP_NUM_THREADS=4 taskset -c 0-4 \
    /home/leonard/git/ellipse-recog/scripts/tools/gpu_lock.sh "$lock" uv run python -u scripts/scale_lookup/bench.py \
    "$@" --gpu-gb 10 >> "$logs/final_$name.log" 2>&1
  echo "$(date '+%F %T') end $name: exit $?" >> "$logs/final.log"
}
if [ "$1" = dev ]; then
  for q in k13 n0526; do run shared "null_$q" nullstat --qset "$q" --design q256; done
  run shared k13_all run --qset k13 --step own+10+30+100+x10+x30+x100 --variants "$V" --tag _fin --lookup "$FORM"
  run shared n0526_all run --qset n0526 --step own+10+30+100+m300+x10+x30+x100 --variants "$V" --tag _fin --lookup "$FORM"
  run exclusive k13_ex run --qset k13 --step own+10+30+100 --variants "$V" --tag _finex --limit 400 --frontend --lookup "$FORM"
  run exclusive n0526_ex run --qset n0526 --step own+10+30+100+m300 --variants "$V" --tag _finex --limit 400 --frontend --lookup "$FORM"
elif [ "$1" = null ]; then    # rule-A statistics of the test sets (own maps only; no joint map needed)
  for q in t_kitti00 t_dcc02 t_nclt0204; do run shared "null_$q" nullstat --qset "$q" --design q256; done
elif [ "$1" = joint ]; then   # the joint maps only (part landmark maps extracted where missing); no query runs
  J="${2:-j10,j30,j100,j316}"
  X=$(echo "$J" | sed 's/j/xj/g')
  for q in t_kitti00 t_dcc02 t_nclt0204; do
    run shared "joint_$q" joint --qset "$q" --steps "$J,$X" --plan "$main/data/work/demos/baseline_scale/plan_1000.json" --tmpdir /media/leonard/T9/ellipse-recog/scale_lookup_tmp
  done
else
  J="${2:-j10,j30,j100,j316}"
  X=$(echo "$J" | sed 's/j/xj/g')
  SETS="${3:-t_kitti00,t_dcc02,t_nclt0204}"
  for q in ${SETS//,/ }; do
    [ -f "$main/data/work/demos/scale_lookup/null/${q}_q256.npz" ] || run shared "null_$q" nullstat --qset "$q" --design q256
    for st in ${J//,/ } ${X//,/ }; do      # one joint map per process (shared lock, a few minutes each)
      run shared "joint_${q}_$st" joint --qset "$q" --steps "$st" --plan "$main/data/work/demos/baseline_scale/plan_1000.json" --tmpdir /media/leonard/T9/ellipse-recog/scale_lookup_tmp
    done
    for st in own ${J//,/ } ${X//,/ }; do      # one process per step; a run stopped by a full GPU is started once more
      f="$main/data/work/demos/scale_lookup/runs/$q/$st/member=65536+ccap=256_fin.jsonl"
      [ -f "$f" ] || run shared "${q}_$st" run --qset "$q" --step "$st" --variants "$V" --tag _fin --lookup "$FORM"
      [ -f "$f" ] || run shared "${q}_$st" run --qset "$q" --step "$st" --variants "$V" --tag _fin --lookup "$FORM"
    done
    for st in own ${J//,/ }; do              # timed runs: exclusive lock, one step each
      f="$main/data/work/demos/scale_lookup/runs/$q/$st/member=65536+ccap=256_finex.jsonl"
      [ -f "$f" ] || run exclusive "${q}_${st}_ex" run --qset "$q" --step "$st" --variants "$V" --tag _finex --limit 400 --frontend --lookup "$FORM"
      case "$st" in j316|j1000)                # the same with stored f32 descriptors (equal answers; time against memory)
        f="$main/data/work/demos/scale_lookup/runs/$q/$st/member=65536+ccap=256_finfex.jsonl"
        [ -f "$f" ] || run exclusive "${q}_${st}_fex" run --qset "$q" --step "$st" --variants "$V" --tag _finfex --limit 400 --frontend --lookup "inplace:fmt=f32,sub=1,quota=256" ;;
      esac
    done
  done
fi
