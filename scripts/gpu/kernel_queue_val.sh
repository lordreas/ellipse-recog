#!/usr/bin/env bash
# Glen Shields validation runs of the given methods of configs/boreas/kernels_gs.toml (run id scale-k-val-<method>).
set -u
cd "$(dirname "$0")/../.."
L=data/work/demos/scale/kernels/logs
mkdir -p $L
for m in "$@"; do
  id=scale-k-val-$m
  scripts/tools/gpu_lock.sh shared env -u PYTHONPATH uv run python -m ellipse_recog.eval.run \
    --config configs/boreas/kernels_gs.toml --methods $m --split validation --no-refine --run-id $id > $L/$id.log 2>&1
  echo "$id exit $? $(date +%T)"
done
