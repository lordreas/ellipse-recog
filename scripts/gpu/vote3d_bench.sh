#!/usr/bin/env bash
# Engine time and working memory of the upright-free voting variants (docs/scale_vote3d.md), the back-end alone
# (scripts/study/kernel_bench.py), relative to ours_gpu_quad_comb in the same process (first and last variant: the
# machine is shared, the drift between them is reported). Shared GPU lock (no exclusive lock in this work):
#   scripts/tools/mem_run.sh 10 scripts/tools/gpu_lock.sh shared scripts/gpu/vote3d_bench.sh <tag> [gs|fw|both]
# Output data/work/demos/scale/vote3d/bench_<split>.csv and bench_<split>_queries.csv.
set -u
cd "$(dirname "$0")/../.."
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
tag=${1:-v3}
which=${2:-both}
L=data/work/demos/scale/vote3d/logs
O=data/work/demos/scale/vote3d
PY="env -u PYTHONPATH uv run python"
G=configs/boreas/vote3d_gs.toml
F=configs/boreas/vote3d_fw.toml
V=${V:-"ours_gpu_quad_comb v3_xyyaw v3_gate10 v3_quat_q v3_quat_nb_q v3_quat_nb_q_z3 v3_perm_q v3_quat_nb_q_d6 ours_gpu_quad_comb"}
echo "bench start $(date +%T) load $(cut -d' ' -f1 /proc/loadavg)"
if [ "$which" != fw ]; then
  $PY scripts/study/kernel_bench.py --split outbound --sets A B B2 C D E --per-set 1000 --tag $tag-gs --out $O \
    --variants $(for v in $V; do echo $G:$v; done) > $L/bench_$tag-gs.log 2>&1
  echo "gs exit $? $(date +%T)"
fi
if [ "$which" != gs ]; then
  $PY scripts/study/kernel_bench.py --split freeway --sets FA FB FC FE FN --per-set 200 --tag $tag-fw --out $O \
    --variants $(for v in $V; do echo $F:$v; done) > $L/bench_$tag-fw.log 2>&1
  echo "fw exit $? $(date +%T)"
fi
echo "bench end $(date +%T) load $(cut -d' ' -f1 /proc/loadavg)"
