#!/usr/bin/env bash
# D3 post-hoc variant (decided after the intra report runs): tree z scaled by 0.1 in map and query, so the
# 3D fit is driven by the stem layout; same tuned engine values otherwise.
set -euo pipefail
cd "$(dirname "$0")/../.."
export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 MKL_NUM_THREADS=2
C=configs/forest/d3_tuned.toml
L=data/work/demos/forest/logs
run() { env -u PYTHONPATH uv run python scripts/forest/d3_treeloc.py --config $C --zscale 0.1 "$@"; }
run --mode inter --query V04 --map V03 --part tune --name zs01_inter_q04_m03 > $L/zs01_inter_q04_m03.log 2>&1
run --mode inter --query V03 --map V04 --part report --name zs01_inter_q03_m04 > $L/zs01_inter_q03_m04.log 2>&1
run --mode intra --variant intra --query V03 --part report --name zs01_intra_v03 --chunk 25 > $L/zs01_intra_v03.log 2>&1
run --mode intra --variant intra --query V04 --part report --name zs01_intra_v04 --chunk 25 > $L/zs01_intra_v04.log 2>&1
env -u PYTHONPATH uv run python scripts/forest/summary_d3.py --prefix zs01_
