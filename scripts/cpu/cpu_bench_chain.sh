#!/usr/bin/env bash
# Timing benches of the CPU methods on the idle machine (docs/scale_cpu.md). Every block waits until other processes use
# less than half a core (measured over 3 s); the load average and the other processes' CPU use during the block are
# stored with every row.
# Threads bound to cores (OMP_PLACES=cores, OMP_PROC_BIND=close): 1, 4 and 8 threads on separate cores, 16 = both
# hardware threads of every core. Usage: scripts/cpu/cpu_bench_chain.sh <tag prefix>
set -uo pipefail
cd "$(dirname "$0")/../.."
p="$1"
logs=data/work/demos/scale/cpu/logs
mkdir -p "$logs"
export OMP_PLACES=cores OMP_PROC_BIND=close CUDA_VISIBLE_DEVICES=""
b() {   # tag, split, ref, variant, extra args
  local tag="$1" split="$2" ref="$3" var="$4"; shift 4
  echo "$(date '+%F %T') start $tag $split $var $* load $(cut -d' ' -f1-3 /proc/loadavg)" >> "$logs/bench_chain.log"
  scripts/tools/mem_run.sh 10 env -u PYTHONPATH uv run python scripts/study/cpu_bench.py --split "$split" \
      --variants "$var" --ref "$ref" --tag "$tag" --wait-idle 0.5 "$@" >> "$logs/bench_$tag.log" 2>&1
  echo "$(date '+%F %T') end $tag rc $? load $(cut -d' ' -f1-3 /proc/loadavg)" >> "$logs/bench_chain.log"
}
GS=configs/boreas/kernels_gs.toml
FW=configs/boreas/freeway_gpu.toml
for v in "a:" "b:simd=ispc" "b2:simd=ispc arch=avx2" "b-store:simd=ispc store=1" "b2-store:simd=ispc arch=avx2 store=1"; do
  tag="$p-${v%%:*}"; cpu="${v#*:}"
  args=(--threads 1 4 8 16); [ -n "$cpu" ] && args+=(--cpu $cpu)
  b "$tag" outbound ours_gpu_tri_comb:idle-gs-tri "$GS:ours_cpu_tri_comb" "${args[@]}"
  b "$tag" outbound ours_gpu_quad_comb:idle-q2-gs "$GS:ours_cpu_quad_comb" "${args[@]}"
  b "$tag" freeway ours_gpu_tri_comb:idle-fw-tri "$FW:ours_cpu_tri_comb" "${args[@]}"
  b "$tag" freeway ours_gpu_quad_comb:idle-q2-fw "$FW:ours_cpu_quad_comb" "${args[@]}"
done
# options at 8 threads: stored float32 descriptors (plain C++), count then write, plain C++ AVX2 build, no prefetch
for v in "a-store:store=1" "a-cw:lookup_mode=countwrite" "a2:arch=avx2" "a-nopf:prefetch=0" "b-nopf:simd=ispc prefetch=0"; do
  tag="$p-${v%%:*}"; cpu="${v#*:}"
  b "$tag" outbound ours_gpu_tri_comb:idle-gs-tri "$GS:ours_cpu_tri_comb" --threads 8 --cpu $cpu
  b "$tag" outbound ours_gpu_quad_comb:idle-q2-gs "$GS:ours_cpu_quad_comb" --threads 8 --cpu $cpu
  b "$tag" freeway ours_gpu_tri_comb:idle-fw-tri "$FW:ours_cpu_tri_comb" --threads 8 --cpu $cpu
  b "$tag" freeway ours_gpu_quad_comb:idle-q2-fw "$FW:ours_cpu_quad_comb" --threads 8 --cpu $cpu
done
