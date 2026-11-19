#!/usr/bin/env bash
# Cloth simulation filter ablation (docs/extractor_csf.md), end to end: one run of configs/boreas/csf.toml on a
# split with the given methods; refuses an existing run id. GPU lock shared, memory limit 10 GB, no ICP.
#   scripts/study/run_csf_e2e.sh <run id> <split> <method> [method ...]
set -euo pipefail
cd "$(dirname "$0")/../.."
id="$1"; split="$2"; shift 2
L=data/work/demos/csf/logs
mkdir -p "$L"
if [ -e "data/work/runs/$id" ]; then echo "data/work/runs/$id exists" >&2; exit 2; fi
OMP_NUM_THREADS=2 scripts/tools/gpu_lock.sh shared scripts/tools/mem_run.sh 10 env -u PYTHONPATH uv run python -m \
  ellipse_recog.eval.run --config configs/boreas/csf.toml --methods "$@" --split "$split" --run-id "$id" \
  > "$L/run_$id.log" 2>&1
