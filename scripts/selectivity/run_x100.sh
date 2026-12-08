#!/usr/bin/env bash
# Out-of-map step x100 for S1-S5 (codes in the joint-map frame) and the orders (K 256); after run_orders.sh. The plain
# sub-cell layout of x100 is built at the first load in the linked folder of this study (host memory rule 10 GB).
set -uo pipefail
cd "$(dirname "$0")"
main="${MAIN_CHECKOUT:-/home/leonard/git/ellipse-recog}"
sd="$main/data/work/demos/selectivity"
while pgrep -f run_orders.sh > /dev/null; do sleep 60; done
VS="member=65536+ccap=256,member=65536+ccap=512,member=65536+ccap=512+code=24+ck,member=65536+ccap=2048+code=24+ck"
for qs in k13 n0526; do
  ./job.sh "x100_$qs" gpux scale_lookup/bench.py run --qset "$qs" --step x100 --variants "$VS" \
    --lookup inplace:fmt=f32,sub=1 --maps-link "$sd/maps/link" --tag _s_v2 --gpu-gb 8 --codes "$sd/bench_codes_v2" \
    --runs "$sd/sl_runs" || echo "failed x100 $qs"
done
echo x100 done
