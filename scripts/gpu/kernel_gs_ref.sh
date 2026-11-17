#!/usr/bin/env bash
# Glen Shields reference runs (step 5 of docs/scale_kernels.md), --no-refine (ICP afterwards with
# scripts/study/kernel_refine.py), shared GPU lock:
#   scripts/gpu/kernel_gs_ref.sh <split> <method> ...   -> run ids scale-k-gs-<split>-<method without ours_gpu_>
set -u
cd "$(dirname "$0")/../.."
L=data/work/demos/scale/kernels/logs
split=$1; shift
for m in "$@"; do
  id=scale-k-gs-$split-${m#ours_gpu_}-nr
  echo "$id start $(date +%T) load $(cut -d' ' -f1 /proc/loadavg)"
  scripts/tools/gpu_lock.sh shared env -u PYTHONPATH uv run python -m ellipse_recog.eval.run \
    --config configs/boreas/kernels_gs.toml --methods $m --split $split --no-refine --run-id $id > $L/$id.log 2>&1
  echo "$id exit $? $(date +%T) load $(cut -d' ' -f1 /proc/loadavg)"
done
