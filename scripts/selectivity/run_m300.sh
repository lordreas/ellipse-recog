#!/usr/bin/env bash
# m300 (n0526) for every order, K 256 and 128, without stored descriptors (fmt none: the GPU budget of 10 GB does not
# hold the 7 GB of stored descriptors of 353 M map triples beside the triples; the answers are the same). After
# run_orders.sh and run_x100.sh.
set -uo pipefail
cd "$(dirname "$0")"
main="${MAIN_CHECKOUT:-/home/leonard/git/ellipse-recog}"
sd="$main/data/work/demos/selectivity"
while pgrep -f "run_orders.sh|run_x100.sh" > /dev/null; do sleep 60; done
for o in ${ORDERS:-even stabmin spread objfirst stabsum}; do
  if [ "$o" = even ]; then lk="inplace:fmt=none,sub=1"; link=""; else lk="inplace:fmt=none,sub=1,order=$o"; link="--maps-link $sd/maps/link"; fi
  MEM_GB=10 ./job.sh "m300_$o" gpux scale_lookup/bench.py run --qset n0526 --step m300 \
    --variants "member=65536+ccap=256,member=65536+ccap=128" --lookup "$lk" $link --tag "_o$o" --gpu-gb 10 \
    --runs "$sd/sl_runs" || echo "failed m300 $o"
done
echo m300 done
