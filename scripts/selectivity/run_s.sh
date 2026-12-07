#!/usr/bin/env bash
# Designs S1-S5 (sub-cell index of scale-lookup + stored descriptors, hash radius 0.8, member room; S3-S5 with the
# shape-code test): own-map statistics of rule A per design, then own map and 100 km of k13 and n0526 (all queries,
# exclusive GPU lock: counts and times from the same runs). One job at a time.
set -euo pipefail
cd "$(dirname "$0")"
main="${MAIN_CHECKOUT:-/home/leonard/git/ellipse-recog}"
sd="$main/data/work/demos/selectivity"
for d in S1 S3 S2 S4 S5; do
  for qs in k13 n0526; do
    [ -f "$sd/null/${qs}_$d.npz" ] || ./job.sh "s_null_${qs}_$d" gpu d2.py nullstat --qset "$qs" --design "$d" || echo "failed null $qs $d"
  done
done
VS="member=65536+ccap=256,member=65536+ccap=512,member=65536+ccap=512+code=24+ck,member=65536+ccap=1024+code=24+ck,member=65536+ccap=2048+code=24+ck"
for qs in k13 n0526; do
  for st in 100 own; do
    ./job.sh "s_${qs}_$st" gpux scale_lookup/bench.py run --qset "$qs" --step "$st" --variants "$VS" \
      --lookup inplace:fmt=f32,sub=1 --tag _s --runs "$sd/sl_runs" || echo "failed $qs $st"
  done
done
for d in S1 S2 S3 S4 S5; do ./job.sh "s_table_$d" cpu d2.py table --design "$d"; done
echo s done
