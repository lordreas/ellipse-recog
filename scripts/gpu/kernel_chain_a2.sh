#!/usr/bin/env bash
# Chain A2, one exclusive hold: timing benches on the freeway (200 queries per set FA, FB, FC, FE, FN), under load.
#   scripts/tools/gpu_lock.sh exclusive scripts/gpu/kernel_chain_a2.sh
set -u
cd "$(dirname "$0")/../.."
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
L=data/work/demos/scale/kernels/logs
PY="env -u PYTHONPATH uv run python"
F=configs/boreas/freeway_gpu.toml
echo "chain A2 start $(date +%T) load $(cut -d' ' -f1 /proc/loadavg)"
$PY scripts/study/kernel_bench.py --split freeway --sets FA FB FC FE FN --per-set 200 --tag fw-tri --variants \
  $F:ours_gpu_tri_s1sub $F:ours_gpu_tri_frozen $F:ours_gpu_tri_s2 $F:ours_gpu_tri_k $F:ours_gpu_tri_k8 \
  $F:ours_gpu_tri_s7_none $F:ours_gpu_tri_k_cap4m $F:ours_gpu_tri_k_nocap > $L/bench_fw_tri.log 2>&1
echo "bench fw tri exit $? $(date +%T)"
$PY scripts/study/kernel_bench.py --split freeway --sets FA FB FC FE FN --per-set 200 --tag fw-quad --variants \
  $F:ours_gpu_quad_s1sub $F:ours_gpu_quad_frozen > $L/bench_fw_quad.log 2>&1
echo "bench fw quad exit $? $(date +%T)"
echo "chain A2 end $(date +%T)"
