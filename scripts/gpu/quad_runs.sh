#!/usr/bin/env bash
# Runs of the quad memory work (docs/scale_quads.md), --no-refine (the common ICP is no longer run, user's decision of
# 2026-11-18), shared GPU lock, 10 GB RAM limit each, one after the other:
#   scripts/gpu/quad_runs.sh <set>:<method>:<run-id> ...
# <set>: gs-validation, gs-test (configs/boreas/kernels_gs.toml) or fw (configs/boreas/freeway_gpu.toml, all five sets).
# Logs: data/work/demos/scale/quads/logs/<run-id>.log
set -u
cd "$(dirname "$0")/../.."
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
L=data/work/demos/scale/quads/logs
mkdir -p $L
for a in "$@"; do
  IFS=: read -r set m id <<< "$a"
  case "$set" in
    gs-validation) args="--config configs/boreas/kernels_gs.toml --split validation" ;;
    gs-test) args="--config configs/boreas/kernels_gs.toml --split test" ;;
    fw) args="--config configs/boreas/freeway_gpu.toml" ;;
    *) echo "unknown set $set"; continue ;;
  esac
  echo "$id start $(date +%T) load $(cut -d' ' -f1 /proc/loadavg)"
  scripts/tools/mem_run.sh 10 scripts/tools/gpu_lock.sh shared env -u PYTHONPATH uv run python -m ellipse_recog.eval.run \
    $args --methods $m --no-refine --run-id $id > $L/$id.log 2>&1
  echo "$id exit $? $(date +%T) load $(cut -d' ' -f1 /proc/loadavg)"
done
