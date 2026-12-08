#!/usr/bin/env bash
# Section 5.1: map-only orders of the sub-cell entries, K = 256 and 128, no code. Own-map statistics of every order and
# K (rule A), then own, 10, 30, 100 km (and m300 for n0526) under the exclusive GPU lock. One job at a time.
set -uo pipefail
cd "$(dirname "$0")"
main="${MAIN_CHECKOUT:-/home/leonard/git/ellipse-recog}"
sd="$main/data/work/demos/selectivity"
ORDERS="${ORDERS:-even stabmin spread objfirst stabsum}"
for o in $ORDERS; do
  for k in 256 128; do
    for qs in k13 n0526; do
      [ -f "$sd/null/${qs}_O_${o}_$k.npz" ] || ./job.sh "onull_${qs}_${o}_$k" gpu d2.py nullstat --qset "$qs" --design "O_${o}_$k" \
        || echo "failed null $qs $o $k"
    done
  done
done
for o in $ORDERS; do
  if [ "$o" = even ]; then lk="inplace:fmt=f32,sub=1"; link=""; else lk="inplace:fmt=f32,sub=1,order=$o"; link="--maps-link $sd/maps/link"; fi
  for qs in n0526 k13; do                      # all steps in one process: one exclusive lock per order and query set
    steps="own+10+30+100"; [ "$qs" = n0526 ] && steps="own+10+30+100+m300"
    ./job.sh "ord_${qs}_$o" gpux scale_lookup/bench.py run --qset "$qs" --step "$steps" \
      --variants "member=65536+ccap=256,member=65536+ccap=128" --lookup "$lk" $link --tag "_o$o" --gpu-gb 8 \
      --runs "$sd/sl_runs" || echo "failed $qs $o"
  done
done
echo orders done
