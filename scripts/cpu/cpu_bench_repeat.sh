#!/usr/bin/env bash
# Repeat of the bench blocks of 2026-11-19 that ran while another process used a core (other_cores above 0.6: a busy
# wait loop of the agent's own monitor). Same tags; scripts/study/cpu_tables.py uses the last row of every tag, variant
# and thread count and leaves out rows with other_cores above 0.6. The raw files keep both.
set -uo pipefail
cd "$(dirname "$0")/../.."
logs=data/work/demos/scale/cpu/logs
export OMP_PLACES=cores OMP_PROC_BIND=close CUDA_VISIBLE_DEVICES=""
b() {   # tag, split, ref, variant, extra args
  local tag="$1" split="$2" ref="$3" var="$4"; shift 4
  echo "$(date '+%F %T') start repeat $tag $split $var $* load $(cut -d' ' -f1-3 /proc/loadavg)" >> "$logs/bench_chain.log"
  scripts/tools/mem_run.sh 10 env -u PYTHONPATH uv run python scripts/study/cpu_bench.py --split "$split" \
      --variants "$var" --ref "$ref" --tag "$tag" --wait-idle 0.5 "$@" >> "$logs/bench_$tag.log" 2>&1
  echo "$(date '+%F %T') end repeat $tag rc $? load $(cut -d' ' -f1-3 /proc/loadavg)" >> "$logs/bench_chain.log"
}
b idle-a freeway ours_gpu_quad_comb:idle-q2-fw configs/boreas/freeway_gpu.toml:ours_cpu_quad_comb --threads 1 4 8 16
b idle-b outbound ours_gpu_tri_comb:idle-gs-tri configs/boreas/kernels_gs.toml:ours_cpu_tri_comb --threads 1 --cpu simd=ispc
b idle-a-store outbound ours_gpu_tri_comb:idle-gs-tri configs/boreas/kernels_gs.toml:ours_cpu_tri_comb --threads 8 --cpu store=1
