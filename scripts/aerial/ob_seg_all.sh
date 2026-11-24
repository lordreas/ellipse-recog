#!/usr/bin/env bash
# Night 2026-11-24 (agent "objects"): the segmentation networks on the 204 tune drone images and the flight-area
# satellite mosaic (scripts/aerial/ob_seg.py, separate environment data/work/envs/objects). Images stay local.
#   bash scripts/aerial/ob_seg_all.sh [model:res:tile ...]
set -euo pipefail
R=/home/leonard/git/ellipse-recog
PY=$R/data/work/envs/objects/.venv/bin/python
FR=$R/data/work/demos/aerial/cache/obj/tune_frames.txt
JOBS=("$@")
[ ${#JOBS[@]} -eq 0 ] && JOBS=(roads:0.3:256 loveda2:0.3:512 loveda:0.3:512)
for j in "${JOBS[@]}"; do
  IFS=: read -r m res tile <<< "$j"
  $R/scripts/tools/gpu_lock.sh shared scripts/tools/mem_run.sh 8 nice -n 10 $PY -I scripts/aerial/ob_seg.py \
    --model "$m" --res "$res" --tile "$tile" --frames "$FR" 2>&1 | grep -v -i warn
done
