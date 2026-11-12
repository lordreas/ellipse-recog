#!/usr/bin/env bash
# D3 with the engine's 4-DoF fit (configs/forest/d3_gravity.toml), all pairs, one process at a time, memory-limited.
set -euo pipefail
cd "$(dirname "$0")/../.."
export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 MKL_NUM_THREADS=2
C=configs/forest/d3_gravity.toml
L=data/work/demos/forest/logs
run() { scripts/tools/mem_run.sh 8 env -u PYTHONPATH uv run python scripts/forest/d3_treeloc.py --config $C "$@"; }
run --mode inter --query V04 --map V03 --part tune --name grav_inter_q04_m03 --debug 40 > $L/grav_inter_q04_m03.log 2>&1
run --mode inter --query V03 --map V04 --part report --name grav_inter_q03_m04 --debug 40 > $L/grav_inter_q03_m04.log 2>&1
run --mode intra --variant intra --query V03 --part report --name grav_intra_v03 --chunk 25 --debug 40 > $L/grav_intra_v03.log 2>&1
run --mode intra --variant intra --query V04 --part report --name grav_intra_v04 --chunk 25 --debug 40 > $L/grav_intra_v04.log 2>&1
scripts/tools/mem_run.sh 4 env -u PYTHONPATH uv run python scripts/forest/summary_d3.py --prefix grav_
