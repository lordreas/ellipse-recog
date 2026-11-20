#!/usr/bin/env bash
# Timing of the upright-free quad reference on the CPU (docs/scale_cpu3d.md): ours_cpu_v3 (= v3_quat_nb_q) in plain C++,
# ISPC, ISPC with stored descriptors, at 1, 8 and 16 threads, on the bench queries of kernel_bench.py (freeway 1,000,
# Glen Shields validation 523); at 8 threads also the 8-byte map quads (plain C++, ISPC) and today's x, y, yaw bins
# (ours_cpu_quad_comb, same three forms) for the cost of the new bins. Answers compared with the GPU bench of
# v3_quat_nb_q (tag g8-a, scripts/cpu/cpu3d_gpu8.sh bench).
# Threads bound to cores (OMP_PLACES=cores, OMP_PROC_BIND=close): 1 and 8 threads on separate cores, 16 = both hardware
# threads of every core. No GPU.
#   scripts/cpu/cpu3d_bench_chain.sh idle     # the lead, idle machine: every block waits until other processes use
#                                             # less than half a core (measured over 3 s)
#   scripts/cpu/cpu3d_bench_chain.sh load-a nowait   # under load (this work)
# Rows: data/work/demos/scale/cpu3d/cpu/bench_<split>.csv (tag <prefix>-<variant>); table: scripts/study/cpu3d_tables.py
set -uo pipefail
cd "$(dirname "$0")/../.."
p="$1"
wait_args=(--wait-idle 0.5)
[ "${2:-}" = nowait ] && wait_args=()
logs=data/work/demos/scale/cpu3d/logs
mkdir -p "$logs"
export OMP_PLACES=cores OMP_PROC_BIND=close CUDA_VISIBLE_DEVICES=""
b() {   # tag, split, ref, variant, extra args
  local tag="$1" split="$2" ref="$3" var="$4"; shift 4
  echo "$(date '+%F %T') start $tag $split $var $* load $(cut -d' ' -f1-3 /proc/loadavg)" >> "$logs/bench_chain.log"
  scripts/tools/mem_run.sh 10 env -u PYTHONPATH uv run python scripts/study/cpu_bench.py --split "$split" \
      --variants "$var" --ref "$ref" --tag "$tag" --out cpu3d/cpu "${wait_args[@]}" "$@" >> "$logs/bench_$tag.log" 2>&1
  echo "$(date '+%F %T') end $tag rc $? load $(cut -d' ' -f1-3 /proc/loadavg)" >> "$logs/bench_chain.log"
}
G=configs/boreas/cpu3d_gs.toml
F=configs/boreas/cpu3d_fw.toml
for v in "a:" "b:simd=ispc" "b-store:simd=ispc store=1"; do
  tag="$p-${v%%:*}"; cpu="${v#*:}"
  args=(--threads 1 8 16); [ -n "$cpu" ] && args+=(--cpu $cpu)
  b "$tag" outbound v3_quat_nb_q:g8-a-gs "$G:ours_cpu_v3" "${args[@]}"
  b "$tag" freeway v3_quat_nb_q:g8-a-fw "$F:ours_cpu_v3" "${args[@]}"
done
# 8-byte map quads, 8 threads
for v in "a8:" "b8:simd=ispc"; do
  tag="$p-${v%%:*}"; cpu="${v#*:}"
  args=(--threads 8); [ -n "$cpu" ] && args+=(--cpu $cpu)
  b "$tag" outbound v3_quat_nb_q:g8-a-gs "$G:ours_cpu_v3_8" "${args[@]}"
  b "$tag" freeway v3_quat_nb_q:g8-a-fw "$F:ours_cpu_v3_8" "${args[@]}"
done
# today's bins (x, y, yaw) in the same session, 8 threads: the cost of the upright-free bins
for v in "old-a:" "old-b:simd=ispc" "old-b-store:simd=ispc store=1"; do
  tag="$p-${v%%:*}"; cpu="${v#*:}"
  args=(--threads 8); [ -n "$cpu" ] && args+=(--cpu $cpu)
  b "$tag" outbound ours_gpu_quad_comb:idle-q2-gs configs/boreas/kernels_gs.toml:ours_cpu_quad_comb "${args[@]}"
  b "$tag" freeway ours_gpu_quad_comb:idle-q2-fw configs/boreas/freeway_gpu.toml:ours_cpu_quad_comb "${args[@]}"
done
