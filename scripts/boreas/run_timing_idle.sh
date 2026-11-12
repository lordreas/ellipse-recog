#!/usr/bin/env bash
# Timing of all methods on an idle machine: one process at a time, validation queries of all sets,
# no ICP (the common ICP is timed in the main runs). Results: data/work/runs/idle-* and
# data/work/bench/*idle*. Usage: scripts/boreas/run_timing_idle.sh [TAG]
set -uo pipefail
cd "$(dirname "$0")/../.."
TAG=${1:-idle}
export OMP_NUM_THREADS=8 OPENBLAS_NUM_THREADS=8 MKL_NUM_THREADS=8
L=data/work/logs; mkdir -p $L data/work/bench
PY="env -u PYTHONPATH uv run python"
state() { echo "== $1: $(date +%H:%M:%S) load $(cut -d' ' -f1-3 /proc/loadavg) gpu $(nvidia-smi --query-gpu=utilization.gpu,memory.used --format=csv,noheader)"; }
run() { local cfg=$1 id=$2; shift 2
  state "$id"
  $PY -m ellipse_recog.eval.run --config configs/boreas/$cfg.toml --split validation --sets A B B2 C D E --no-refine \
      --run-id "$TAG-$id" --methods "$@" > "$L/timing-$TAG-$id.log" 2>&1; echo "   exit $?"; }
state start
$PY scripts/bench/query_bench.py --split validation --sets A B B2 C D E --out data/work/bench/query_validation_$TAG.jsonl > $L/timing-$TAG-query_bench.log 2>&1; echo "   query_bench exit $?"
state extract
$PY scripts/bench/extract_bench.py --name $TAG --device-times > $L/timing-$TAG-extract.log 2>&1; echo "   extract_bench exit $?"
state lookup
$PY scripts/bench/lookup_bench.py --parts interleaved --tag $TAG > $L/timing-$TAG-lookup.log 2>&1; echo "   lookup_bench exit $?"
run gpu gpu ours_gpu_vote_live
run gpu gpu-dense ours_gpu_vote_dense
run gpu gpu-top ours_gpu
run vote vote ours_vote
run bevplace bev50 bevplace_top50
run bevplace bev1 bevplace
run main ours ours
run main btc btc
run main sc scan_context_filtered
run main megaloc visual_megaloc
state bevplace_check
$PY scripts/boreas/bevplace_check.py timing --n 100 --top-k 50 > $L/timing-$TAG-bevcheck50.log 2>&1
$PY scripts/boreas/bevplace_check.py timing --n 100 --top-k 1 > $L/timing-$TAG-bevcheck1.log 2>&1
state end
