#!/usr/bin/env bash
# Several D4 vote jobs of the agent "desc" in parallel under ONE shared GPU lock (the window between other agents'
# exclusive timing jobs is short; every job here takes under 30 minutes).
#   bash scripts/aerial/ds_d4_window.sh <job> [<job> ...]
# job: f8:<quarter> | d12f8:<quarter> (25 pieces of the 2,460 km2 map in the order of sc_r1_check.ORDER) |
#      d12off | f8t16 (the 4 pieces of 100 km2)
set -uo pipefail
cd "$(dirname "$0")/../.."
export WORK_ROOT=${WORK_ROOT:-/home/leonard/git/ellipse-recog/data/work}
LOCK=/home/leonard/git/ellipse-recog/scripts/tools/gpu_lock.sh
L=$WORK_ROOT/demos/aerial/desc/logs
PY="env -u PYTHONPATH OMP_NUM_THREADS=3 .venv/bin/python"
thr() { $PY -c "import json; print(json.load(open('$WORK_ROOT/demos/aerial/desc/thr_sp50_m32.json'))['$2/1/$1']['thr'])"; }
T5=$(thr 8 h5k); T12=$(thr 8 h12k)
BASE="--half 24800 --size 5000 --overlap 200 --B 512 --order stable --strips 0 --count-variant d_harris05_d12k_ow4_z19 --piece-dirs --gpu-gb ${GPUGB:-3}"
STD=configs/aerial/standard/single.toml
M5="--map-dir harris05_d5k_ow4 --qvariant d_harris05_d5k_ow4_z19"
M12="--map big_d_harris05_d12k_ow4_z19 --map-dir harris05_d12k_ow4 --qvariant d_harris05_d12k_ow4_z19"
ALL=$($PY -c "import sys; sys.path.insert(0, 'scripts/aerial'); from sc_r1_check import ORDER; print(' '.join(map(str, ORDER)))")
read -r -a P <<< "$ALL"
CMDS=()
for j in "$@"; do
  case "$j" in
    f8:*)    q=${j#f8:};    PCS=$(IFS=,; echo "${P[*]:$((q * 25)):25}")
             CMDS+=("scripts/tools/mem_run.sh 6 $PY scripts/aerial/ds_run.py --desc-thr $T5 -- --tag ds-f8 $BASE $M5 --config $STD --pieces $PCS > $L/ds-f8-q$q.log 2>&1") ;;
    d12f8:*) q=${j#d12f8:}; PCS=$(IFS=,; echo "${P[*]:$((q * 25)):25}")
             CMDS+=("scripts/tools/mem_run.sh 6 $PY scripts/aerial/ds_run.py --desc-thr $T12 --desc-set h12kbox --desc-qset h12k -- --tag ds-d12f8 $BASE $M12 --config $STD --pieces $PCS > $L/ds-d12f8-q$q.log 2>&1") ;;
    d12off)  CMDS+=("scripts/tools/mem_run.sh 6 $PY scripts/aerial/ds_run.py --desc-off --desc-thr 0 --desc-set h12kbox --desc-qset h12k -- --tag ds-d12off $BASE $M12 --config $STD --pieces 44,45,54,55 > $L/ds-d12off.log 2>&1") ;;
    f8t16)   CMDS+=("scripts/tools/mem_run.sh 6 $PY scripts/aerial/ds_run.py --desc-thr $T5 -- --tag ds-f8t16 $BASE $M5 --config configs/aerial/ds/c64_h25_f10n10_kbL_t16q16k.toml --pieces 44,45,54,55 > $L/ds-f8t16.log 2>&1") ;;
    *) echo "unknown job $j"; exit 2 ;;
  esac
done
INNER=""
for c in "${CMDS[@]}"; do INNER+="$c & "; done
INNER+="wait"
echo "$(date +%T) waiting for the lock: $*"
$LOCK shared bash -c "$INNER"
echo "$(date +%T) done: $*"
