#!/usr/bin/env bash
# Robustness, candidate (b): a deeper second pass (512, 1,024, 2,048 per sub-cell, no code) for the queries without an
# answer in the first pass; own-map statistics of each depth, runs on n0526 own, 100 km, x100 (all queries; the
# combination with the first pass is made offline). After run_accum.sh.
set -uo pipefail
cd "$(dirname "$0")"
main="${MAIN_CHECKOUT:-/home/leonard/git/ellipse-recog}"
sd="$main/data/work/demos/selectivity"
while pgrep -f run_accum.sh > /dev/null; do sleep 60; done
for d in T512 T1024 T2048; do
  [ -f "$sd/null/n0526_$d.npz" ] || ./job.sh "tier_null_$d" gpu d2.py nullstat --qset n0526 --design "$d" || echo "failed null $d"
done
V="member=65536+ccap=256,member=65536+ccap=512,member=65536+ccap=1024,member=65536+ccap=2048"
./job.sh tier_own gpu scale_lookup/bench.py run --qset n0526 --step own+100 --variants "$V" --lookup inplace:fmt=none,sub=1 \
  --tag _tier --gpu-gb 10 --runs "$sd/sl_runs" || echo "failed tier own 100"
./job.sh tier_x100 gpu scale_lookup/bench.py run --qset n0526 --step x100 --variants "$V" --lookup inplace:fmt=none,sub=1 \
  --maps-link "$sd/maps/link" --tag _tier --gpu-gb 10 --runs "$sd/sl_runs" || echo "failed tier x100"
echo tier done
