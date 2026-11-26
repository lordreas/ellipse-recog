#!/usr/bin/env bash
# D4 runs of the agent "desc" (docs/sat_desc.md), TUNE part only: the piece vote of the standard variant with the
# descriptor test (scripts/aerial/ds_run.py) on the pieces of the 2,460 km2 map (200 m overlap).
#   P=4|25|100 bash scripts/aerial/ds_d4_runs.sh <variant> [<variant> ...]
# variants: off (no test: identity with the reference run), f8 / f16 (test with 1/8 or 1/16 of the chance pairs per
# corner pair, rule min), f8h30 (f8 with 3.0 m and 15 deg in the lookup), f8t16 (f8 with 16 query neighbours, cap
# 16,384), d12f8 / d12off (the dense corners, 12,000 per km2, as the landmarks of the triples, with and without
# the test; the pieces of that map are built on the first run). Thresholds: desc/thr_sp50_m32.json (after the
# direction test).
set -uo pipefail
cd "$(dirname "$0")/../.."
export WORK_ROOT=${WORK_ROOT:-/home/leonard/git/ellipse-recog/data/work}
LOCK=/home/leonard/git/ellipse-recog/scripts/tools/gpu_lock.sh
L=$WORK_ROOT/demos/aerial/desc/logs
mkdir -p "$L"
PY="env -u PYTHONPATH OMP_NUM_THREADS=3 .venv/bin/python"
P=${P:-4}
case "$P" in
  1) PIECES=44 ;;
  4) PIECES=44,45,54,55 ;;
  25) PIECES=$($PY -c "import sys; sys.path.insert(0, 'scripts/aerial'); from sc_global import nested; print(','.join(map(str, nested(25))))") ;;
  100) PIECES=$($PY -c "import sys; sys.path.insert(0, 'scripts/aerial'); from sc_r1_check import ORDER; print(','.join(map(str, ORDER)))") ;;
esac
STD=configs/aerial/standard/single.toml
BASE="--half 24800 --size 5000 --overlap 200 --B 512 --order stable --strips 0 --count-variant d_harris05_d12k_ow4_z19 --piece-dirs --gpu-gb ${GPUGB:-4}"
COMMON="$BASE --map-dir harris05_d5k_ow4 --qvariant d_harris05_d5k_ow4_z19"
DENSE="$BASE --map big_d_harris05_d12k_ow4_z19 --map-dir harris05_d12k_ow4 --qvariant d_harris05_d12k_ow4_z19"
thr() { $PY -c "import json; print(json.load(open('$WORK_ROOT/demos/aerial/desc/thr_sp50_m32.json'))['${2:-h5k}/1/$1']['thr'])"; }
run() {   # tag, desc args, config (a run that stops for want of GPU memory is started again; finished pieces are kept)
  local tag=$1 dargs=$2 cfg=$3
  for try in $(seq 1 20); do
    if $LOCK shared scripts/tools/mem_run.sh 10 $PY scripts/aerial/ds_run.py $dargs -- --tag "$tag" $COMMON \
        --config "$cfg" --pieces "$PIECES" > "$L/$tag.try.log" 2>&1; then cat "$L/$tag.try.log" >> "$L/$tag.log"; return 0; fi
    cat "$L/$tag.try.log" >> "$L/$tag.log"
    grep -q "out of memory\|OUT_OF_MEMORY\|ALLOC_FAILED" "$L/$tag.try.log" || break
    echo "$tag: GPU memory, try $try failed $(date +%T)"; sleep 120
  done
  echo "FAILED $tag"
}
for v in "$@"; do
  case "$v" in
    off)   run ds-off "--desc-off --desc-thr 0" $STD ;;
    f8)    run ds-f8 "--desc-thr $(thr 8)" $STD ;;
    f16)   run ds-f16 "--desc-thr $(thr 16)" $STD ;;
    f8h30) run ds-f8h30 "--desc-thr $(thr 8)" configs/aerial/ds/c64_h30_f15n10_kbL_t12q4k.toml ;;
    f8t16) run ds-f8t16 "--desc-thr $(thr 8)" configs/aerial/ds/c64_h25_f10n10_kbL_t16q16k.toml ;;
    d12f8) COMMON="$DENSE" run ds-d12f8 "--desc-thr $(thr 8 h12k) --desc-set h12kbox --desc-qset h12k" $STD ;;
    d12off) COMMON="$DENSE" run ds-d12off "--desc-off --desc-thr 0 --desc-set h12kbox --desc-qset h12k" $STD ;;
    *) echo "unknown variant $v" ;;
  esac
done
