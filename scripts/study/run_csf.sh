#!/usr/bin/env bash
# Cloth simulation filter ablation (docs/extractor_csf.md), object level on Glen Shields validation: for every
# variant given (default: all cloth variants of configs/boreas/csf.toml), fill its object cache (4 worker
# processes, one thread each) and compute the object-level numbers; then the table. One job at a time.
#   scripts/study/run_csf.sh [variant ...]
set -euo pipefail
cd "$(dirname "$0")/../.."
L=data/work/demos/csf/logs
mkdir -p "$L"
vs=("$@")
[ ${#vs[@]} -gt 0 ] || vs=(csf_base csf_lib csf_r05 csf_r2 csf_rig1 csf_rig2 csf_smooth csf_t05)
for v in "${vs[@]}"; do
  OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 scripts/tools/mem_run.sh 10 env -u PYTHONPATH uv run python \
    scripts/study/csf_ground.py extract --variant "$v" --workers 4 > "$L/extract_$v.log" 2>&1
  env -u PYTHONPATH uv run python scripts/study/csf_ground.py objects --variant "$v" > "$L/objects_$v.log" 2>&1
done
env -u PYTHONPATH uv run python scripts/study/csf_ground.py table > "$L/table.log" 2>&1
