#!/usr/bin/env bash
# All ImLPR jobs in protocol order (docs/baseline_imlpr.md section 9), one job at a time, unattended per phase.
#   scripts/imlpr/all.sh sanity checkpoint, MulRan DCC descriptors, the paper's protocol (a check of the port only)
#   scripts/imlpr/all.sh dev    development descriptors of both KITTI row forms and both NCLT intensity forms, the two
#                               choices (OUT/variants.json), development rows, thresholds of the five tasks
#                               (thresholds.json, OUT/frozen.json), lists of the timed runs. Then: commit the frozen
#                               values (configs/lidar_benchmarks/imlpr_frozen.json) BEFORE the test phase.
#   scripts/imlpr/all.sh test   refuses to start unless imlpr_frozen.json is committed; test descriptors, each test
#                               sequence once, tables and map size
#   scripts/imlpr/all.sh time   full-chain timed runs (exclusive GPU lock, one hold per set, a few minutes each)
# Log: data/work/demos/imlpr/logs/all.log. GPU memory of every job below 1 GB (network, map descriptors).
set -uo pipefail
here="$(cd "$(dirname "$0")" && pwd)"
repo="$(cd "$here/../.." && pwd)"
main=/home/leonard/git/ellipse-recog
out="$main/data/work/demos/imlpr"; logd="$out/logs"; mkdir -p "$logd"
log() { echo "$(date '+%F %T') $*" | tee -a "$logd/all.log"; }
PY="$repo/.venv/bin/python"; [ -x "$PY" ] || PY="$main/.venv/bin/python"
PYI="$main/data/work/envs/imlpr/venv/bin/python"
E=(env -u PYTHONPATH -u KITTI_POSES WORK_ROOT=$main/data/work BOREAS_ROOT=$main/data/boreas OMP_NUM_THREADS=4)
C="$here/chain.sh"
cpu() { "$main/scripts/tools/mem_run.sh" 10 "${E[@]}" "$@" >> "$logd/eval.log" 2>&1; }
gpu() { "$main/scripts/tools/gpu_lock.sh" shared "$main/scripts/tools/mem_run.sh" 10 "${E[@]}" "$@" >> "$logd/rows.log" 2>&1; }
step() { "$@"; local rc=$?; log "$* exit $rc"; [ "$rc" -eq 0 ] || { log "stop"; exit 1; }; }
variant() { "$PY" -c "import json; print(json.load(open('$out/variants.json')).get('$1', ''))"; }

case "$1" in
  sanity)
    step "$here/setup.sh" weights
    step "$C" desc mulran DCC01,DCC02,DCC03
    step cpu "$PY" "$here/eval.py" sanity
    log "sanity done: see $out/sanity.json" ;;
  dev)
    step "$here/setup.sh" weights
    step "$C" desc kitti 07,09,13,15,16,18,03,04,10
    step "$C" desc kitti 07,09,13,15,16,18,03,04,10 beam
    step "$C" desc mulran Riverside03,Riverside01
    step "$C" desc nclt 2012-01-15,2012-05-26,2012-08-20
    step "$C" desc nclt 2012-01-15,2012-05-26,2012-08-20 inv
    step cpu "$PY" "$here/eval.py" kitti_variant
    step cpu "$PY" "$here/eval.py" nclt_variant
    KV="$(variant kitti)"; NV="$(variant nclt)"; log "chosen: KITTI rows '${KV:-linear}', NCLT intensity '${NV:-raw}'"
    step "$C" desc kitti 00 "$KV"
    step gpu "$PY" "$here/rows.py" kgl --phase dev
    for t in klc mlc mxs nclt; do step gpu "$PY" "$here/rows.py" "$t" --phase dev; done
    for t in kgl klc mlc mxs nclt; do step cpu "$PY" "$here/eval.py" thresholds --task "$t"; done
    step cpu "$PY" "$here/rows.py" timeplan
    log "dev done: commit configs/lidar_benchmarks/imlpr_frozen.json (copy of $out/frozen.json) before 'all.sh test'" ;;
  test)
    ( cd "$repo" && git ls-files --error-unmatch configs/lidar_benchmarks/imlpr_frozen.json > /dev/null 2>&1 ) \
      || { log "test refused: configs/lidar_benchmarks/imlpr_frozen.json is not committed"; exit 1; }
    cmp -s "$repo/configs/lidar_benchmarks/imlpr_frozen.json" "$out/frozen.json" \
      || { log "test refused: the committed frozen values differ from $out/frozen.json"; exit 1; }
    KV="$(variant kitti)"; NV="$(variant nclt)"
    step "$C" desc kitti 02,05,06,08 "$KV"
    step "$C" desc mulran KAIST01,KAIST02,KAIST03,Riverside02,Sejong01,Sejong02
    step "$C" desc nclt 2012-02-04,2012-03-17,2012-06-15,2012-09-28,2012-11-16,2013-02-23 "$NV"
    step gpu env KITTI_POSES=semantic "$PY" "$here/rows.py" kgl --phase test
    for t in klc mlc mxs nclt; do step gpu "$PY" "$here/rows.py" "$t" --phase test; done
    step gpu "$PY" "$here/rows.py" sejong
    step cpu env KITTI_POSES=semantic "$PY" "$here/eval.py" tables
    step cpu env KITTI_POSES=semantic "$PY" "$here/eval.py" mapsize
    log "test done" ;;
  time)
    for s in kitti13 nclt0526 mulran_r03; do
      step "$main/scripts/tools/gpu_lock.sh" exclusive "$main/scripts/tools/mem_run.sh" 10 env -u PYTHONPATH \
        OMP_NUM_THREADS=5 "$PYI" -I "$here/timing.py" --set "$s"
    done
    log "time done" ;;
  *) echo "usage: all.sh sanity|dev|test|time" >&2; exit 2 ;;
esac
