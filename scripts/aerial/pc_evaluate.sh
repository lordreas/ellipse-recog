#!/usr/bin/env bash
# Evaluation of one piece run (brief "pieces"; tune part only): per-query CSVs (B per piece and global choose, with the
# not-in-map control of the flight pieces left out), the decision study, the thresholds of the 100 km2 control carried
# over, the table.
#   bash scripts/aerial/pc_evaluate.sh <tag> <run-id prefix>
#   e.g. bash scripts/aerial/pc_evaluate.sh h12500_p5_dir_b512 pc-tune-B12.5km-P5-dir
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
$M scripts/aerial/pc_decide.py --tag "$TAG"
$M scripts/aerial/pc_decide.py --tag "$TAG" --global-choose
$M scripts/aerial/pc_carry.py --calib "$CAL" --apply "pc-decide-$TAG" "pc-decide-$TAG-gc" --rules bound gap1 gap10
$M scripts/aerial/pc_table.py "$RUN-g*-s?"
