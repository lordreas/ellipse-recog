#!/usr/bin/env bash
# Code-size ablation of the agent "desc" (docs/sat_desc.md section 9), AMtown01 tune part.
#   bash scripts/aerial/ds_size_runs.sh raw                  # raw map and query descriptors (GPU, shared lock)
#   bash scripts/aerial/ds_size_runs.sh window <code> [...]  # dense votes with each code on the 30 pieces of the 625 km2
#                                                            # map and its control, in parallel under one shared lock
#   bash scripts/aerial/ds_size_runs.sh chain <code>         # lists (625 km2 + control), code count, decision, table
set -uo pipefail
cd "$(dirname "$0")/../.."
export WORK_ROOT=${WORK_ROOT:-/home/leonard/git/ellipse-recog/data/work}
LOCK=/home/leonard/git/ellipse-recog/scripts/tools/gpu_lock.sh
L=$WORK_ROOT/demos/aerial/desc/logs
PY="env -u PYTHONPATH OMP_NUM_THREADS=2 .venv/bin/python"
PCS=22,23,24,25,26,32,33,34,35,36,37,42,43,44,45,46,47,52,53,54,55,56,57,62,63,64,65,66,74,75
case "$1" in
  raw)
    $LOCK shared scripts/tools/mem_run.sh 10 $PY scripts/aerial/ds_size.py rawmap --workers 3 > "$L/size-rawmap.log" 2>&1
    $LOCK shared scripts/tools/mem_run.sh 8 $PY scripts/aerial/ds_size.py rawquery > "$L/size-rawquery.log" 2>&1 ;;
  window)
    shift
    INNER=""
    for c in "$@"; do
      INNER+="scripts/tools/mem_run.sh 6 $PY scripts/aerial/ds_run.py --desc-code $c --desc-set h12kbox -- --tag ds-size-$c \
--half 24800 --size 5000 --overlap 200 --B 512 --order stable --strips 0 --count-variant d_harris05_d12k_ow4_z19 \
--piece-dirs --gpu-gb 3 --config configs/aerial/standard/single.toml --map big_d_harris05_d12k_ow4_z19 \
--map-dir harris05_d12k_ow4 --qvariant d_harris05_d12k_ow4_z19 --pieces $PCS > $L/size-vote-$c.log 2>&1 & "
    done
    INNER+="wait"
    $LOCK shared bash -c "$INNER" ;;
  all)      # after the raw stores: two GPU windows, then the evaluation of every code
    until grep -q "raw query descriptors" "$L/size-rawquery.log" 2>/dev/null; do sleep 30; done
    bash "$0" window raw pca64 pca32 pca16 pca8 pca4 pca2
    bash "$0" window bin128 bin64 bin32 bin16 q4x16 pq8
    for c in raw pca64 pca32 pca16 pca8 pca4 pca2 bin128 bin64 bin32 bin16 q4x16 pq8; do
      bash "$0" chain "$c" > "$L/size-chain-$c.log" 2>&1
    done
    echo ALL-DONE ;;
  chain)
    c=$2
    for s in lists rescore decide table; do
      scripts/tools/mem_run.sh 10 $PY scripts/aerial/ds_size_eval.py $s --code "$c" || exit 1
    done ;;
esac
