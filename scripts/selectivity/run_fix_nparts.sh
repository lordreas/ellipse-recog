#!/usr/bin/env bash
# NCLT plan parts with the placement yaw (map_attrs_v2), started apart at the lead's request: two workers on two cores.
set -uo pipefail
cd "$(dirname "$0")"
sd="${MAIN_CHECKOUT:-/home/leonard/git/ellipse-recog}/data/work/demos/selectivity"
for st in 100 30 10; do CORES=3-4 ./job.sh "fix_nparts_$st" gpu map_attrs.py parts --plan nclt0204/all --step "$st" --workers 2; done
touch "$sd/map_attrs_v2/.nclt_done"
