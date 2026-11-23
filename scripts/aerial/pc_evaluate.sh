#!/usr/bin/env bash
# Evaluation of one piece run (brief "pieces"; tune part only): per-query CSVs (B per piece and global choose, with the
# not-in-map control of the flight pieces left out), hypothesis lists of 100 and 1,000, the decision study, the
# thresholds of the 100 km2 control carried over (gap rule and the bound with the local term scaled), the table, the
# list coverage.
#   bash scripts/aerial/pc_evaluate.sh <tag> <run-id prefix>
#   e.g. bash scripts/aerial/pc_evaluate.sh h12500_p5_dir_b512 pc-tune-B12.5km-P5-dir
#   CAL=pc-decide-h5000_single_dircd12k_b512 bash scripts/aerial/pc_evaluate.sh h12500_p5_dircd12k_b512 pc-tune-B12.5km-P5-dircd12k
set -uo pipefail
cd "$(dirname "$0")/../.."
export WORK_ROOT=${WORK_ROOT:-/home/leonard/git/ellipse-recog/data/work}
TAG=$1
RUN=$2
CAL=${CAL:-pc-decide-h5000_single_dir_b512}
M="scripts/tools/mem_run.sh 10 env -u PYTHONPATH uv run python"
$M scripts/aerial/pc_eval.py --tag "$TAG" --run "$RUN"
$M scripts/aerial/pc_eval.py --tag "$TAG" --run "$RUN" --global-choose
$M scripts/aerial/pc_eval.py --tag "$TAG" --run "$RUN" --drop-flight
$M scripts/aerial/pc_eval.py --tag "$TAG" --run "$RUN" --global-choose --drop-flight
$M scripts/aerial/pc_eval.py --tag "$TAG" --run "$RUN" --B 512 --nhyp 1000 --only-hyp
$M scripts/aerial/pc_eval.py --tag "$TAG" --run "$RUN" --B 512 --nhyp 1000 --only-hyp --drop-flight
$M scripts/aerial/pc_decide.py --tag "$TAG"
$M scripts/aerial/pc_decide.py --tag "$TAG" --global-choose
$M scripts/aerial/pc_carry.py --calib "$CAL" --apply "pc-decide-$TAG" "pc-decide-$TAG-gc" --rules bound gap1 gap10
$M scripts/aerial/pc_bound.py --calib "$CAL" --apply "pc-decide-$TAG"
$M scripts/aerial/pc_table.py "$RUN-g*-s?"
$M scripts/aerial/pc_lists.py $(ls $WORK_ROOT/demos/aerial/results/ | grep -E "^$RUN-g512-s[03].csv$" | sed 's/.csv$//')
