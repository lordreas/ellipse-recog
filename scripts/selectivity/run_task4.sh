#!/usr/bin/env bash
# Task 4: map codes of the distractor parts, the joint maps, then the bench runs (exclusive GPU lock), one job at a time.
set -euo pipefail
cd "$(dirname "$0")"
bd="${MAIN_CHECKOUT:-/home/leonard/git/ellipse-recog}/data/work/demos/selectivity/bench"
./job.sh map_attrs_parts gpu map_attrs.py parts --step 100 --workers 2
./job.sh bench4_maps cpu bench4.py maps
for step in ${STEPS:-own 10 30 100}; do
  for v in ${VARIANTS:-base code21 code24 type}; do
    [ -f "$bd/runs/${step}_${v}.jsonl" ] || ./job.sh "bench4_${step}_${v}" gpux bench4.py run --step "$step" --variant "$v" --every 2 || echo "failed $step $v"
  done
done
echo task4 done
