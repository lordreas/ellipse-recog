#!/usr/bin/env bash
# ORACLE (LiDAR, all 523 Glen Shields validation queries, compact3 objects): true level-2 triples within the query cap
# of the engine (largest span first, 1,024 / 4,096).
#   bash scripts/limits/lv_oracle_cap.sh
set -uo pipefail
cd "$(dirname "$0")/../.."
export BOREAS_ROOT=${BOREAS_ROOT:-/home/leonard/git/ellipse-recog/data/boreas}
export WORK_ROOT=${WORK_ROOT:-/home/leonard/git/ellipse-recog/data/work}
M="scripts/tools/mem_run.sh 8 env -u PYTHONPATH OMP_NUM_THREADS=3 nice -n 10 uv run python scripts/limits/lv_oracle_lidar.py"
$M --every 1 --rules compact3 --out lv-oracle-lidar-all --cap 1024
$M --every 1 --rules compact3 --out lv-oracle-lidar-all --cap 4096
