#!/usr/bin/env bash
# Task A: 256 per sub-cell + code (S0): own-map statistics, runs at own, 100 km and x100 (n0526, shared lock).
set -uo pipefail
cd "$(dirname "$0")"
main="${MAIN_CHECKOUT:-/home/leonard/git/ellipse-recog}"
sd="$main/data/work/demos/selectivity"
[ -f "$sd/null/n0526_S0.npz" ] || ./job.sh tA_null gpu d2.py nullstat --qset n0526 --design S0
./job.sh tA_own gpu scale_lookup/bench.py run --qset n0526 --step own --variants member=65536+ccap=256+code=24+ck \
  --lookup inplace:fmt=f32,sub=1 --tag _s_v2 --gpu-gb 8 --runs "$sd/sl_runs"
./job.sh tA_far gpu scale_lookup/bench.py run --qset n0526 --step 100+x100 --variants member=65536+ccap=256+code=24+ck \
  --lookup inplace:fmt=f32,sub=1 --maps-link "$sd/maps/link" --tag _s_v2 --gpu-gb 8 --codes "$sd/bench_codes_v2" \
  --runs "$sd/sl_runs"
echo taskA done
