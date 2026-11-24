#!/usr/bin/env bash
# ORACLE of the hash levels on LiDAR (Glen Shields validation, every 5th query): level-2 neighbour rules.
#   bash scripts/limits/lv_oracle_lidar.sh
set -uo pipefail
cd "$(dirname "$0")/../.."
export BOREAS_ROOT=${BOREAS_ROOT:-/home/leonard/git/ellipse-recog/data/boreas}
export WORK_ROOT=${WORK_ROOT:-/home/leonard/git/ellipse-recog/data/work}
M="scripts/tools/mem_run.sh 8 env -u PYTHONPATH OMP_NUM_THREADS=3 nice -n 10 uv run python scripts/limits/lv_oracle_lidar.py"
$M --every 5 --rules compact2 compact3 --min-span2 10
$M --every 5 --rules compact2 compact3 --min-dist2 3
$M --every 5 --rules compact2 compact3 --min-span2 10 --min-dist2 3 --take2 6
