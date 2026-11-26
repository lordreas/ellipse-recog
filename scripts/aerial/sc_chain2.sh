#!/usr/bin/env bash
# Further GPU runs of the agent "scaling" (docs/sat_scaling.md; TUNE PART ONLY), after scripts/aerial/sc_chain.sh time.
#   bash scripts/aerial/sc_chain2.sh resident   # the 25 pieces of the 625 km2 map resident on the GPU, query by query;
#                                               # then the same with the query side shared by the pieces
#   bash scripts/aerial/sc_chain2.sh budget     # the vote with a budget of candidates (rarest triples first) and the
#                                               # same number of triples at random
# Every job holds the exclusive GPU lock (times and memory are reported) and a memory limit of 10 GB.
set -uo pipefail
cd "$(dirname "$0")/../.."
export BOREAS_ROOT=${BOREAS_ROOT:-/home/leonard/git/ellipse-recog/data/boreas}
export WORK_ROOT=${WORK_ROOT:-/home/leonard/git/ellipse-recog/data/work}
LOCK=/home/leonard/git/ellipse-recog/scripts/tools/gpu_lock.sh
L=$WORK_ROOT/demos/aerial/scaling/logs
mkdir -p "$L"
PY="scripts/tools/mem_run.sh 10 env -u PYTHONPATH uv run python"
P25=22,23,24,25,26,32,33,34,35,36,42,43,44,45,46,52,53,54,55,56,62,63,64,65,66
case "$1" in
  resident)
    $LOCK exclusive $PY scripts/aerial/sc_resident.py --tag sc-res25 --pieces $P25 >> "$L/sc-res25.log" 2>&1
    $LOCK exclusive $PY scripts/aerial/sc_resident.py --tag sc-res25-shared --pieces $P25 --shared-query \
      >> "$L/sc-res25-shared.log" 2>&1 ;;
  budget)
    $LOCK exclusive $PY scripts/aerial/sc_budget.py --tag sc-budget --sizes 4 25 100 --budgets 5e6 2e7 \
      >> "$L/sc-budget.log" 2>&1
    $LOCK exclusive $PY scripts/aerial/sc_budget.py --tag sc-budget-random --sizes 25 --budgets 5e6 2e7 --random \
      >> "$L/sc-budget-random.log" 2>&1 ;;
  *) echo "unknown step $1"; exit 2 ;;
esac
