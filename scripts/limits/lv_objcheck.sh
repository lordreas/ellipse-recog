#!/usr/bin/env bash
# The object check (mode "objcheck", brief "levels"): the cross-dataset sample again (with the examined groups recorded)
# and the leave-one-out maps of docs/cross_dataset.md section 4 (every answer there is a false answer; truth placed as
# in all5bu), all queries of the left-out pack.
#   bash scripts/limits/lv_objcheck.sh
set -uo pipefail
cd "$(dirname "$0")/../.."
export WORK_ROOT=${WORK_ROOT:-/home/leonard/git/ellipse-recog/data/work}
export BOREAS_ROOT=${BOREAS_ROOT:-/home/leonard/git/ellipse-recog/data/boreas}
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True OMP_NUM_THREADS=1
LOCK=/home/leonard/git/ellipse-recog/scripts/tools/gpu_lock.sh
L=$WORK_ROOT/demos/limits/logs
M=ours_gpu_tri_comb_lv2o3
run() {
  local map=$1 id=$2 packs=$3; shift 3
  nice -n 10 scripts/tools/mem_run.sh 10 $LOCK shared env -u PYTHONPATH uv run python scripts/cross/cross.py run \
    --config configs/limits/lv_gs.toml --map "$map" --packs $packs --methods $M --run-id "$id" --gpu-gb 2 "$@" \
    >> "$L/$id.log" 2>&1 || echo "FAILED $id"
}
run joint:all5bu lv-cross3-all5bu "gs-val@2 gs-test@20 fw@80 cc venman@5 d2@4"
run joint:loo-cc lv-loo-cc cc --truth-like all5bu
run joint:loo-venman lv-loo-venman venman --truth-like all5bu
run joint:loo-d2 lv-loo-d2 d2 --truth-like all5bu
