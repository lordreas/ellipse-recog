#!/usr/bin/env bash
# Task 2: map and query attributes (GPU front-end) and the labelled candidates (CPU), one job at a time.
set -euo pipefail
cd "$(dirname "$0")"
pd="${MAIN_CHECKOUT:-/home/leonard/git/ellipse-recog}/data/work/demos/selectivity/pairs"
for s in ${SETS:-nclt mulran}; do
  [ -f "$pd/${s}_queries.npz" ] || ./job.sh "pairs_extract_$s" gpu pairs.py extract --set "$s" --n 150
  [ -f "$pd/${s}_cands.npz" ] || ./job.sh "pairs_cands_$s" cpu pairs.py cands --set "$s"
done
echo task2 done
