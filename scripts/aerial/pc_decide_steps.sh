#!/usr/bin/env bash
# The decision part of scripts/aerial/pc_evaluate.sh alone (the per-query CSVs exist): decision study, thresholds of the
# 100 km2 control carried over, the bound with the scaled local term, table, list coverage. Tune part only.
#   CAL=pc-decide-h5000_single_dircd12k_b512 bash scripts/aerial/pc_decide_steps.sh <tag> <run-id prefix>
set -uo pipefail
cd "$(dirname "$0")/../.."
export WORK_ROOT=${WORK_ROOT:-/home/leonard/git/ellipse-recog/data/work}
TAG=$1
RUN=$2
CAL=${CAL:-pc-decide-h5000_single_dir_b512}
M="scripts/tools/mem_run.sh 10 env -u PYTHONPATH uv run python"
$M scripts/aerial/pc_decide.py --tag "$TAG"
$M scripts/aerial/pc_decide.py --tag "$TAG" --global-choose
$M scripts/aerial/pc_carry.py --calib "$CAL" --apply "pc-decide-$TAG" "pc-decide-$TAG-gc" --rules bound gap1 gap10
$M scripts/aerial/pc_bound.py --calib "$CAL" --apply "pc-decide-$TAG"
$M scripts/aerial/pc_table.py "$RUN-g*-s?"
$M scripts/aerial/pc_lists.py $(ls $WORK_ROOT/demos/aerial/results/ | grep -E "^$RUN-g512-s[03].csv$" | sed 's/.csv$//')
