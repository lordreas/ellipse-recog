#!/usr/bin/env bash
# Level-2 pairs of objects (all level-1 triples, 8 neighbours at >= 10 m) on the 100 km2 map in 4 pieces of 5 km
# (tune, single images, all 204 queries; brief "levels"), then the per-query files.
#   bash scripts/aerial/lv_pairs100.sh
set -uo pipefail
cd "$(dirname "$0")/../.."
export WORK_ROOT=${WORK_ROOT:-/home/leonard/git/ellipse-recog/data/work}
LOCK=/home/leonard/git/ellipse-recog/scripts/tools/gpu_lock.sh
L=$WORK_ROOT/demos/aerial/pieces_logs
PY="env -u PYTHONPATH OMP_NUM_THREADS=1 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True nice -n 10 uv run python"
T=lv_h5000_p5_pall8
A="--half 5000 --size 5000 --form pairs --rule all --take2 8 --min-dist2 10 --gpu-gb 3"
scripts/tools/mem_run.sh 10 $PY scripts/aerial/lv_run.py --tag $T $A --build-only >> "$L/$T.log" 2>&1
$LOCK shared scripts/tools/mem_run.sh 10 $PY scripts/aerial/lv_run.py --tag $T $A >> "$L/$T.log" 2>&1 || echo "FAILED $T"
scripts/tools/mem_run.sh 10 $PY scripts/aerial/lv_eval.py --tag $T --run lv-tune-B5km-P5-pall8 --nhyp 100 1000
