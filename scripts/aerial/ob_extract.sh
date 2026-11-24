#!/usr/bin/env bash
# Night 2026-11-24 (agent "objects"): object landmarks from the segmentations (scripts/aerial/ob_objects.py, separate
# environment data/work/envs/objects). One job per argument: "<name>|<arguments of ob_objects.py>".
#   bash scripts/aerial/ob_extract.sh "ob_rj_roads|--seg seg_roads_030 --type rj --road p0"
# Without arguments: every object set of docs/sat_objects.md.
set -euo pipefail
R=/home/leonard/git/ellipse-recog
PY=$R/data/work/envs/objects/.venv/bin/python
export OMP_NUM_THREADS=3
JOBS=("$@")
if [ ${#JOBS[@]} -eq 0 ]; then
  JOBS=(
    "ob_rj_roads|--seg seg_roads_030 --type rj --road p0"
    "ob_rc_roads|--seg seg_roads_030 --type rc --road p0"
    "ob_rj_roads_s3|--seg seg_roads_030 --type rj --road p0 --spur 3 --r1 2 --r2 5"
    "ob_rj_lv5|--seg seg_loveda_030 --type rj --road c3"
    "ob_rc_lv5|--seg seg_loveda_030 --type rc --road c3"
    "ob_lj_lv5|--seg seg_loveda_030 --type lj --min-region 25"
    "ob_lj_lv5_m100|--seg seg_loveda_030 --type lj --min-region 100"
    "ob_lj_lv2|--seg seg_loveda2_030 --type lj --min-region 25"
    "ob_vb_lv5|--seg seg_loveda_030 --type blob --blob-class 6 --amin 10 --amax 400"
    "ob_vb_lv5_big|--seg seg_loveda_030 --type blob --blob-class 6 --amin 100 --amax 2000"
    "ob_bb_lv5|--seg seg_loveda_030 --type blob --blob-class 2 --amin 20 --amax 600"
  )
fi
for j in "${JOBS[@]}"; do
  name="${j%%|*}"; args="${j#*|}"
  # shellcheck disable=SC2086
  scripts/tools/mem_run.sh 8 nice -n 10 $PY -I scripts/aerial/ob_objects.py --name "$name" $args 2>&1 | tail -1
done
