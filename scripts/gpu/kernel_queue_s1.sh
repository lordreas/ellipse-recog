#!/usr/bin/env bash
# Equality runs of item S1 (docs/scale_kernels.md): Glen Shields test, then the freeway (all sets) for the
# triples and the quads, lookup that tests in place with cells of 1 x radius.
set -u
cd "$(dirname "$0")/../.."
L=data/work/demos/scale/kernels/logs
mkdir -p $L
run() {  # lock id config method extra...
  local lock=$1 id=$2 cfg=$3 m=$4; shift 4
  PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True scripts/tools/gpu_lock.sh $lock env -u PYTHONPATH uv run python \
    -m ellipse_recog.eval.run --config $cfg --methods $m --no-refine --run-id $id "$@" > $L/$id.log 2>&1
  echo "$id exit $? $(date +%T)"
}
run shared scale-k-test-tri-s1sub configs/boreas/kernels_gs.toml ours_gpu_tri_s1sub --split test
run exclusive scale-k-fw-tri-s1sub configs/boreas/freeway_gpu.toml ours_gpu_tri_s1sub
run exclusive scale-k-fw-quad-s1sub configs/boreas/freeway_gpu.toml ours_gpu_quad_s1sub
