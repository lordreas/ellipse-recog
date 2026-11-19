#!/usr/bin/env bash
# Cloth simulation filter ablation (docs/extractor_csf.md) on DigiForests: the standard D2 evaluation with the 4-DoF
# fit (scripts/forest/run_d2_gravity.sh, without the debug files) and the frozen line of configs/forest/d2.toml
# [frozen_gravity] (scripts/forest/d2_apply_frozen.py), for the frozen extractor variant "trunks" (repeated under new
# names: check of the driver) and "trunks_csf" (the same values, ground step = cloth). Objects of trunks_csf first:
#   OMP_NUM_THREADS=1 env -u PYTHONPATH uv run python scripts/forest/d2_digiforests.py extract --plot m1 --variant trunks_csf
#   (and --plot d2). Results: data/work/demos/forest/results/csf-d2g_*.
set -euo pipefail
cd "$(dirname "$0")/../.."
export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 MKL_NUM_THREADS=2
L=data/work/demos/csf/logs
mkdir -p "$L"
D2="scripts/tools/gpu_lock.sh shared scripts/tools/mem_run.sh 8 env -u PYTHONPATH uv run python scripts/forest/d2_digiforests.py"
G='"vote_dof": "gravity", "accept_count": 0.0, "accept_slope": 0.0'
E='"extra": {"fit": "gravity", "lookup_chunk": 128}'
X="--map-session 2023-03_exp20-d2"
vs=("$@")
[ ${#vs[@]} -gt 0 ] || vs=(trunks trunks_csf)
for v in "${vs[@]}"; do
  for n in "csf-d2g_m1_$v" "csf-d2g_d2x_$v" "csf-d2g_d2_$v"; do
    if [ -e "data/work/demos/forest/results/$n.csv" ]; then echo "$n exists" >&2; exit 2; fi
  done
  $D2 eval --plot m1 --variant "$v" --level2 --part tune --chance --engine-json "{$G, $E}" --name "csf-d2g_m1_$v" > "$L/forest_m1_$v.log" 2>&1
  $D2 eval --plot d2 --variant "$v" --level2 --part report $X --chance --engine-json "{$G, $E}" --name "csf-d2g_d2x_$v" > "$L/forest_d2x_$v.log" 2>&1
  $D2 eval --plot d2 --variant "$v" --level2 --part report --engine-json "{$G, $E}" --name "csf-d2g_d2_$v" > "$L/forest_d2_$v.log" 2>&1
  env -u PYTHONPATH uv run python scripts/forest/d2_apply_frozen.py "csf-d2g_m1_$v" "csf-d2g_d2x_$v" "csf-d2g_d2_$v" > "$L/forest_frozen_$v.log" 2>&1
done
