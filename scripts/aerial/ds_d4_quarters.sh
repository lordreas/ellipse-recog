#!/usr/bin/env bash
# The D4 vote of one variant on the whole 2,460 km2 map (agent "desc"), as GPU jobs of at most 25 pieces each (shared
# lock; every job well under 30 minutes, so that the exclusive jobs of other agents can start in between).
#   bash scripts/aerial/ds_d4_quarters.sh f8|d12f8
set -uo pipefail
cd "$(dirname "$0")/../.."
export WORK_ROOT=${WORK_ROOT:-/home/leonard/git/ellipse-recog/data/work}
LOCK=/home/leonard/git/ellipse-recog/scripts/tools/gpu_lock.sh
L=$WORK_ROOT/demos/aerial/desc/logs
PY="env -u PYTHONPATH OMP_NUM_THREADS=3 .venv/bin/python"
thr() { $PY -c "import json; print(json.load(open('$WORK_ROOT/demos/aerial/desc/thr_sp50_m32.json'))['$2/1/$1']['thr'])"; }
BASE="--half 24800 --size 5000 --overlap 200 --B 512 --order stable --strips 0 --count-variant d_harris05_d12k_ow4_z19 --piece-dirs --gpu-gb ${GPUGB:-4} --config configs/aerial/standard/single.toml"
case "$1" in
  f8)    TAG=ds-f8; DARGS="--desc-thr $(thr 8 h5k)"; MAP="--map-dir harris05_d5k_ow4 --qvariant d_harris05_d5k_ow4_z19" ;;
  d12f8) TAG=ds-d12f8; DARGS="--desc-thr $(thr 8 h12k) --desc-set h12kbox --desc-qset h12k"
         MAP="--map big_d_harris05_d12k_ow4_z19 --map-dir harris05_d12k_ow4 --qvariant d_harris05_d12k_ow4_z19" ;;
  *) echo "unknown variant $1"; exit 2 ;;
esac
ALL=$($PY -c "import sys; sys.path.insert(0, 'scripts/aerial'); from sc_r1_check import ORDER; print(' '.join(map(str, ORDER)))")
read -r -a P <<< "$ALL"
for q in 0 1 2 3; do
  PIECES=$(IFS=,; echo "${P[*]:$((q * 25)):25}")
  for try in $(seq 1 20); do
    if $LOCK shared scripts/tools/mem_run.sh 10 $PY scripts/aerial/ds_run.py $DARGS -- --tag "$TAG" $BASE $MAP \
        --pieces "$PIECES" > "$L/$TAG-q$q.try.log" 2>&1; then cat "$L/$TAG-q$q.try.log" >> "$L/$TAG-q$q.log"; break; fi
    cat "$L/$TAG-q$q.try.log" >> "$L/$TAG-q$q.log"
    grep -q "out of memory\|OUT_OF_MEMORY\|ALLOC_FAILED" "$L/$TAG-q$q.try.log" || { echo "FAILED $TAG q$q"; exit 1; }
    echo "$TAG q$q: GPU memory, try $try failed $(date +%T)"; sleep 120
  done
  echo "$TAG quarter $q done $(date +%T)"
done
