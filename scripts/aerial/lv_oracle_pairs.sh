#!/usr/bin/env bash
# ORACLE of level-2 pairs of triangle objects at 100 km2 (tune; brief "levels"): object rules and neighbours.
#   bash scripts/aerial/lv_oracle_pairs.sh > $WORK_ROOT/demos/aerial/diag/lv_oracle_pairs.log 2>&1
set -uo pipefail
cd "$(dirname "$0")/../.."
export WORK_ROOT=${WORK_ROOT:-/home/leonard/git/ellipse-recog/data/work}
M="scripts/tools/mem_run.sh 10 env -u PYTHONPATH OMP_NUM_THREADS=3 nice -n 10 uv run python scripts/aerial/lv_oracle_pairs.py"
$M --rules compact1 compact2 compact3 all --take 8
$M --rules compact1 compact2 compact3 --take 32
$M --rules all span10-30 --take 32 --min-dist 10
$M --rules all span10-30 --take 8 --min-dist 10
$M --rules all span10-30 --take 16 --min-dist 10
$M --rules compact2 compact3 --take 64
