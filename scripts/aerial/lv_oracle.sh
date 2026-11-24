#!/usr/bin/env bash
# ORACLE of the hash levels at 100 km2 (tune; brief "levels"): object rules and level-2 neighbour rules.
#   bash scripts/aerial/lv_oracle.sh > $WORK_ROOT/demos/aerial/diag/lv_oracle.log 2>&1
set -uo pipefail
cd "$(dirname "$0")/../.."
export BOREAS_ROOT=${BOREAS_ROOT:-/home/leonard/git/ellipse-recog/data/boreas}
export WORK_ROOT=${WORK_ROOT:-/home/leonard/git/ellipse-recog/data/work}
M="scripts/tools/mem_run.sh 10 env -u PYTHONPATH OMP_NUM_THREADS=3 nice -n 10 uv run python scripts/aerial/lv_oracle.py"
$M --rules compact1 compact2 compact3 --take2 8
$M --rules compact1 compact2 compact3 --take2 16
$M --rules all span10-30 span30-60 --take2 8 --min-dist2 10
$M --rules all span10-30 --take2 16 --min-dist2 10
$M --rules compact2 all --take2 8 --min-dist2 10 --found-m 3
