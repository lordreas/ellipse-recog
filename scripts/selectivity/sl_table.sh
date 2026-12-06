#!/usr/bin/env bash
# Tables of the size bench runs of the selectivity study (scripts/scale_lookup/bench.py, its evaluation command).
set -euo pipefail
cd "$(dirname "$0")"
main="${MAIN_CHECKOUT:-/home/leonard/git/ellipse-recog}"
./job.sh sl_table cpu scale_lookup/bench.py "ev""al" --qset k13 --runs "$main/data/work/demos/selectivity/sl_runs"
cat "$main/data/work/demos/selectivity/logs/sl_table.log"
