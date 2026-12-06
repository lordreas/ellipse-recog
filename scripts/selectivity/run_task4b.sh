#!/usr/bin/env bash
# Task 4, second pass: kept candidates stored (tag _k) and the combined variant type + code, steps 30 and 100.
set -euo pipefail
cd "$(dirname "$0")"
main="${MAIN_CHECKOUT:-/home/leonard/git/ellipse-recog}"
sd="$main/data/work/demos/selectivity"
for step in ${STEPS:-own 10 30 100}; do
  ./job.sh "sl_k13_${step}_k" gpux scale_lookup/bench.py run --qset k13 --step "$step" --limit 400 \
    --variants "${VARIANTS:-code=21,type,type+code=21}" --runs "$sd/sl_runs" --tag _k || echo "failed $step"
done
echo task4b done
