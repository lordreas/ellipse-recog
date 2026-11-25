#!/usr/bin/env bash
# The object check on the leave-one-out maps of Glen Shields and the freeway (docs/cross_dataset.md section 4): an
# answer at the true place through the other Boreas map is right, every other answer is false (more negatives for
# the risk count of the object check; brief "levels").
#   bash scripts/limits/lv_objcheck2.sh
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
run joint:loo-gs lv-lofgs "gs-val gs-test@4" --truth-like all5bu
run joint:loo-fw lv-loffw "fw@8" --truth-like all5bu
