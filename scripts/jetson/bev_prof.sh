#!/usr/bin/env bash
# Jetson: nsys profile of our chain (docs/jetson_bevplace.md, profile). Usage: bash bev_prof.sh <set> [limit] [extra env...]
set -uo pipefail
B=~/ellipse-recog-bench
export WORK_ROOT=$B/work CUPY_CACHE_DIR=$B/cupy_cache NVIDIA_TF32_OVERRIDE=0
. $B/venv/bin/activate
cd $B/repo_bev
P=$WORK_ROOT/demos/jetson/bev/prof
mkdir -p $P
s=$1; n=${2:-20}; tag=${3:-base}
uptime > $P/${s}_${tag}.uptime
nsys profile -f true -o $P/${s}_${tag} --trace=cuda,nvtx,osrt --sample=cpu --cudabacktrace=none \
    python scripts/jetson/bev_bench.py ours --set $s --tag prof_$tag --limit $n --reps 1 > $P/${s}_${tag}.log 2>&1
for r in cuda_gpu_kern_sum cuda_api_sum cuda_gpu_mem_time_sum; do
    nsys stats -q -r $r -f csv -o $P/${s}_${tag} $P/${s}_${tag}.nsys-rep > /dev/null 2>&1
done
echo done $s $tag
