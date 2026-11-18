#!/usr/bin/env bash
# Timing benches of the quad memory work (docs/scale_quads.md) on the idle machine, exclusive GPU lock:
#   scripts/tools/mem_run.sh 10 scripts/tools/gpu_lock.sh exclusive scripts/gpu/quad_bench.sh <tag>
# Glen Shields validation (523 queries) and 1,000 freeway queries (200 per set), the back-end alone
# (scripts/study/kernel_bench.py); answers compared with the first variant. Output data/work/demos/scale/quads/.
set -u
cd "$(dirname "$0")/../.."
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
tag=${1:-idle-q}
L=data/work/demos/scale/quads/logs
O=data/work/demos/scale/quads
PY="env -u PYTHONPATH uv run python"
G=configs/boreas/kernels_gs.toml
F=configs/boreas/freeway_gpu.toml
V="ours_gpu_quad_k ours_gpu_quad_n2 ours_gpu_quad_n1 ours_gpu_quad_c2 ours_gpu_quad_c1 ours_gpu_quad_k8 ours_gpu_quad_comb ours_gpu_quad_comb_alt ours_gpu_quad_comb8"
echo "bench start $(date +%T) load $(cut -d' ' -f1 /proc/loadavg)"
$PY scripts/study/kernel_bench.py --split outbound --sets A B B2 C D E --per-set 1000 --tag $tag-gs --out $O \
  --variants $(for v in $V; do echo $G:$v; done) > $L/bench_$tag-gs.log 2>&1; echo "gs exit $? $(date +%T)"
$PY scripts/study/kernel_bench.py --split freeway --sets FA FB FC FE FN --per-set 200 --tag $tag-fw --out $O \
  --variants $(for v in $V; do echo $F:$v; done) > $L/bench_$tag-fw.log 2>&1; echo "fw exit $? $(date +%T)"
echo "bench end $(date +%T) load $(cut -d' ' -f1 /proc/loadavg)"
