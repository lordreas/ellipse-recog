#!/usr/bin/env bash
# Part 1 of docs/scale_cpu3d.md: the quad reference v3_quat_nb_q with 8-byte map quads (v3_quat_nb_q8) on the GPU.
#   scripts/cpu/cpu3d_gpu8.sh runs    # full sets (shared GPU lock, --no-refine): Glen Shields validation, test, freeway
#   scripts/cpu/cpu3d_gpu8.sh bench <tag>   # engine time and GPU memory, 16 against 8 bytes (exclusive GPU lock),
#                                           # the 16-byte form first and last (drift of the load)
# Logs: data/work/demos/scale/cpu3d/logs/; bench tables data/work/demos/scale/cpu3d/bench_<split>*.csv
set -u
cd "$(dirname "$0")/../.."
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
L=data/work/demos/scale/cpu3d/logs
O=data/work/demos/scale/cpu3d
mkdir -p $L
PY="env -u PYTHONPATH uv run python"
run() {   # run id, args
  local id="$1"; shift
  echo "$(date '+%F %T') start $id load $(cut -d' ' -f1-3 /proc/loadavg)" >> $L/chain.log
  nice -n 10 scripts/tools/mem_run.sh 10 scripts/tools/gpu_lock.sh shared $PY -m ellipse_recog.eval.run "$@" \
      --methods v3_quat_nb_q8 --no-refine --run-id "$id" --resume > $L/$id.log 2>&1
  echo "$(date '+%F %T') end $id rc $? load $(cut -d' ' -f1-3 /proc/loadavg)" >> $L/chain.log
}
case "${1:-}" in
  runs)
    run scale-c3-g8-gs-val --config configs/boreas/cpu3d_gs.toml --split validation
    run scale-c3-g8-gs-test --config configs/boreas/cpu3d_gs.toml --split test
    run scale-c3-g8-fw --config configs/boreas/cpu3d_fw.toml ;;
  bench)
    tag="${2:-g8}"
    G=configs/boreas/cpu3d_gs.toml
    F=configs/boreas/cpu3d_fw.toml
    echo "$(date '+%F %T') bench start $tag load $(cut -d' ' -f1-3 /proc/loadavg)" >> $L/chain.log
    scripts/tools/mem_run.sh 10 scripts/tools/gpu_lock.sh exclusive $PY scripts/study/kernel_bench.py --split outbound \
        --sets A B B2 C D E --per-set 1000 --tag $tag-gs --out $O \
        --variants $G:v3_quat_nb_q $G:v3_quat_nb_q8 $G:v3_quat_nb_q > $L/bench_$tag-gs.log 2>&1
    scripts/tools/mem_run.sh 10 scripts/tools/gpu_lock.sh exclusive $PY scripts/study/kernel_bench.py --split freeway \
        --sets FA FB FC FE FN --per-set 200 --tag $tag-fw --out $O \
        --variants $F:v3_quat_nb_q $F:v3_quat_nb_q8 $F:v3_quat_nb_q > $L/bench_$tag-fw.log 2>&1
    echo "$(date '+%F %T') bench end $tag load $(cut -d' ' -f1-3 /proc/loadavg)" >> $L/chain.log ;;
  *) echo "usage: cpu3d_gpu8.sh runs | bench <tag>"; exit 2 ;;
esac
