#!/usr/bin/env bash
# Chain A of the kernel work, one short exclusive GPU hold: the timing benches on Glen Shields validation (523
# queries, every triple and quad variant). Times are measured under load (load average stored per variant).
#   scripts/tools/gpu_lock.sh exclusive scripts/gpu/kernel_chain_a.sh
set -u
cd "$(dirname "$0")/../.."
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
L=data/work/demos/scale/kernels/logs
mkdir -p $L
PY="env -u PYTHONPATH uv run python"
G=configs/boreas/kernels_gs.toml
echo "chain A start $(date +%T) load $(cut -d' ' -f1 /proc/loadavg)"
$PY scripts/study/kernel_bench.py --split outbound --sets A B B2 C D E --per-set 1000 --tag gs-tri --variants \
  configs/boreas/gpu.toml:ours_gpu_tri_live $G:ours_gpu_tri_s1 $G:ours_gpu_tri_s1sub $G:ours_gpu_tri_s2 \
  $G:ours_gpu_tri_s7_f16 $G:ours_gpu_tri_s7_rel8 $G:ours_gpu_tri_s7_none \
  $G:ours_gpu_tri_s7_rel8_c2 $G:ours_gpu_tri_s7_none_c2 $G:ours_gpu_tri_s7_f16_merge_dz \
  > $L/bench_gs_tri.log 2>&1; echo "bench gs tri exit $? $(date +%T)"
$PY scripts/study/kernel_bench.py --split outbound --sets A B B2 C D E --per-set 1000 --tag gs-quad --variants \
  configs/boreas/gpu.toml:ours_gpu_vote_live $G:ours_gpu_quad_s1 $G:ours_gpu_quad_s1sub \
  > $L/bench_gs_quad.log 2>&1; echo "bench gs quad exit $? $(date +%T)"
echo "chain A end $(date +%T)"
