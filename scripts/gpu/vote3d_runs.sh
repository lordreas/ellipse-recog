#!/usr/bin/env bash
# Runs of the upright-free voting (docs/scale_vote3d.md), --no-refine, shared GPU lock, 10 GB RAM limit each, one after
# the other:
#   scripts/gpu/vote3d_runs.sh <set>:<run-id>:<method>[,<method>...] ...
# <set>: gs-validation, gs-test (configs/boreas/vote3d_gs.toml) or fw (configs/boreas/vote3d_fw.toml, all five sets).
# Logs: data/work/demos/scale/vote3d/logs/<run-id>.log
set -u
cd "$(dirname "$0")/../.."
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
L=data/work/demos/scale/vote3d/logs
mkdir -p $L
for a in "$@"; do
  IFS=: read -r set id ms <<< "$a"
  case "$set" in
    gs-validation) args="--config configs/boreas/vote3d_gs.toml --split validation" ;;
    gs-test) args="--config configs/boreas/vote3d_gs.toml --split test" ;;
    fw) args="--config configs/boreas/vote3d_fw.toml" ;;
    *) echo "unknown set $set"; continue ;;
  esac
  echo "$id start $(date +%T) load $(cut -d' ' -f1 /proc/loadavg)"
  scripts/tools/mem_run.sh 10 scripts/tools/gpu_lock.sh shared env -u PYTHONPATH uv run python -m ellipse_recog.eval.run \
    $args --methods ${ms//,/ } --no-refine --run-id $id > $L/$id.log 2>&1
  echo "$id exit $? $(date +%T) load $(cut -d' ' -f1 /proc/loadavg)"
done
