#!/usr/bin/env bash
# Decision scores of the report-part runs (no choice on them; the thresholds come from the tune 100 km2 controls):
#   bash scripts/aerial/pc_report_scores.sh 0 "100 625 2460"
set -uo pipefail
cd "$(dirname "$0")/../.."
export WORK_ROOT=${WORK_ROOT:-/home/leonard/git/ellipse-recog/data/work}
S=${1:?strip}
SIZES=${2:-"100 625 2460"}
if [ "$S" = 0 ]; then N=dircd12k; else N=dircd12kq4k; fi
M="scripts/tools/mem_run.sh 10 env -u PYTHONPATH uv run python"
for A in $SIZES; do
  case $A in
    100) $M scripts/aerial/pc_decide.py --tag rep_h5000_single_$N-s$S --control-tag rep_h5000_single_nim_$N-s$S --B 8 128 512 ;;
    625) $M scripts/aerial/pc_decide.py --tag rep_h12500_p5_$N-s$S --B 8 128 512 ;;
    2460) $M scripts/aerial/pc_decide.py --tag rep_h24800_p5o200_$N-s$S --B 8 128 512 ;;
  esac
done
