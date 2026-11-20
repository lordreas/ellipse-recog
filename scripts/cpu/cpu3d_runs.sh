#!/usr/bin/env bash
# Full-set runs of docs/scale_cpu3d.md (--no-refine, 10 GB RAM limit, nice 10). CPU runs without a GPU
# (CUDA_VISIBLE_DEVICES=""), 3 threads (cpu.threads of configs/boreas/cpu3d_*.toml); the old CPU variants of
# kernels_gs.toml (8 threads in their config) are bound to 3 processors with taskset.
#   scripts/cpu/cpu3d_runs.sh cpu      # ours_cpu_v3 (+ _rot, _8) on Glen Shields validation and test; the freeway with
#                                      # ours_cpu_v3_store (ISPC, stored descriptors: the same answers, 3-4 times faster)
#   scripts/cpu/cpu3d_runs.sh old      # ours_cpu_tri_comb, ours_cpu_quad_comb on Glen Shields validation (no vote3d)
#   scripts/cpu/cpu3d_runs.sh gpu      # v3_quat_nb_q with this code on Glen Shields validation (shared GPU lock)
# Logs: data/work/demos/scale/cpu3d/logs/<run id>.log, chain.log
set -u
cd "$(dirname "$0")/../.."
L=data/work/demos/scale/cpu3d/logs
mkdir -p $L
PY="env -u PYTHONPATH uv run python -m ellipse_recog.eval.run"
run() {   # run id, prefix command..., -- runner args
  local id="$1"; shift
  echo "$(date '+%F %T') start $id load $(cut -d' ' -f1-3 /proc/loadavg)" >> $L/chain.log
  "$@" --no-refine --run-id "$id" --resume > $L/$id.log 2>&1
  echo "$(date '+%F %T') end $id rc $? load $(cut -d' ' -f1-3 /proc/loadavg)" >> $L/chain.log
}
CPU=(env CUDA_VISIBLE_DEVICES= nice -n 10 scripts/tools/mem_run.sh 10)
case "${1:-}" in
  cpu)
    run scale-c3-cpu-gs-val "${CPU[@]}" $PY --config configs/boreas/cpu3d_gs.toml --split validation \
        --methods ours_cpu_v3 ours_cpu_v3_rot ours_cpu_v3_8
    run scale-c3-cpu-gs-test "${CPU[@]}" $PY --config configs/boreas/cpu3d_gs.toml --split test \
        --methods ours_cpu_v3 ours_cpu_v3_8
    run scale-c3-cpu-fw "${CPU[@]}" $PY --config configs/boreas/cpu3d_fw.toml --methods ours_cpu_v3_store ;;
  final)   # Glen Shields validation with the final engine (commit 50a1101: neighbour rows of interior bins in order)
    run scale-c3-cpu-gs-val2 "${CPU[@]}" $PY --config configs/boreas/cpu3d_gs.toml --split validation \
        --methods ours_cpu_v3 ours_cpu_v3_store ;;
  old)
    run scale-c3-old-gs-val "${CPU[@]}" taskset -c 5-7 $PY --config configs/boreas/kernels_gs.toml --split validation \
        --methods ours_cpu_tri_comb ours_cpu_quad_comb ;;
  gpu)
    run scale-c3-gpu-gs-val nice -n 10 scripts/tools/mem_run.sh 10 scripts/tools/gpu_lock.sh shared $PY \
        --config configs/boreas/cpu3d_gs.toml --split validation --methods v3_quat_nb_q ;;
  *) echo "usage: cpu3d_runs.sh cpu | old | gpu | final"; exit 2 ;;
esac
