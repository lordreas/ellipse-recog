#!/usr/bin/env bash
# Freeway runs of kernel methods (configs/boreas/freeway_gpu.toml), shared GPU lock (GPU memory below 6 GB),
# one after the other: scripts/gpu/kernel_fw_runs.sh <run-id>=<method> ...  (queries with --no-refine)
set -u
cd "$(dirname "$0")/../.."
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
L=data/work/demos/scale/kernels/logs
mkdir -p $L
for a in "$@"; do
  id=${a%%=*}; m=${a#*=}
  echo "$id start $(date +%T) load $(cut -d' ' -f1 /proc/loadavg)"
  scripts/tools/gpu_lock.sh shared env -u PYTHONPATH uv run python -m ellipse_recog.eval.run \
    --config configs/boreas/freeway_gpu.toml --methods $m --no-refine --run-id $id > $L/$id.log 2>&1
  echo "$id exit $? $(date +%T) load $(cut -d' ' -f1 /proc/loadavg)"
done
