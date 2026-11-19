#!/usr/bin/env bash
# Full-set runs of the CPU methods for the identity check against the stored GPU runs (docs/scale_cpu.md): Glen Shields
# validation and test, freeway (all five sets). No GPU (CUDA_VISIBLE_DEVICES=""), 10 GB RAM limit, --no-refine.
# Usage: scripts/cpu/cpu_runs.sh <run-id prefix> [methods...]   (default: ours_cpu_tri_comb ours_cpu_quad_comb)
# Logs: data/work/demos/scale/cpu/logs/<run id>.log
set -uo pipefail
cd "$(dirname "$0")/../.."
prefix="$1"; shift
methods=("${@:-ours_cpu_tri_comb ours_cpu_quad_comb}")
[ $# -eq 0 ] && methods=(ours_cpu_tri_comb ours_cpu_quad_comb)
logs=data/work/demos/scale/cpu/logs
mkdir -p "$logs"
run() {   # run id, config, extra args
  local id="$1" cfg="$2"; shift 2
  echo "$(date '+%F %T') start $id load $(cut -d' ' -f1-3 /proc/loadavg)" >> "$logs/chain.log"
  CUDA_VISIBLE_DEVICES="" scripts/tools/mem_run.sh 10 env -u PYTHONPATH uv run python -m ellipse_recog.eval.run \
      --config "$cfg" --methods "${methods[@]}" --no-refine --run-id "$id" --resume "$@" > "$logs/$id.log" 2>&1
  echo "$(date '+%F %T') end $id rc $? load $(cut -d' ' -f1-3 /proc/loadavg)" >> "$logs/chain.log"
}
run "$prefix-gs-val" configs/boreas/kernels_gs.toml --split validation
run "$prefix-gs-test" configs/boreas/kernels_gs.toml --split test
run "$prefix-fw" configs/boreas/freeway_gpu.toml
