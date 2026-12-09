#!/usr/bin/env bash
# Robustness, step 1: ORACLE diagnosis of the final design (quota 256, fmt none) on k13 (own, 10, 30, 100) and n0526
# (own, 100, 1,000 km on the joint map of the plan nclt0204/all, whose own map is NCLT 2012-01-15). Shared GPU lock.
set -uo pipefail
cd "$(dirname "$0")"
main="${MAIN_CHECKOUT:-/home/leonard/git/ellipse-recog}"
J="$main/data/work/demos/scale_lookup/maps/joint/ours_u_t_nclt0204_j1000/map"
for st in own 10 30 100; do ./job.sh "rd_k13_$st" gpu robust_diag.py run --qset k13 --step "$st" || echo "failed k13 $st"; done
for st in own 100; do ./job.sh "rd_n0526_$st" gpu robust_diag.py run --qset n0526 --step "$st" || echo "failed n0526 $st"; done
./job.sh rd_n0526_1000 gpu robust_diag.py run --qset n0526 --step 1000 --map-dir "$J" || echo "failed n0526 1000"
echo diag done
