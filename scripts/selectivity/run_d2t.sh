#!/usr/bin/env bash
# Times of design D2 under the exclusive GPU lock, 400 queries, own map and 100 km of both sets: the query codes in
# PyTorch (D2) and in the CUDA kernel (D2 + ck), in one process per step.
set -euo pipefail
cd "$(dirname "$0")"
main="${MAIN_CHECKOUT:-/home/leonard/git/ellipse-recog}"
sd="$main/data/work/demos/selectivity"
V="member=65536+ccap=16384+code=24"
for qs in n0526 k13; do
  for st in 100 own; do
    ./job.sh "d2t_${qs}_$st" gpux scale_lookup/bench.py run --qset "$qs" --step "$st" --variants "$V,$V+ck,member=65536+ccap=4096" \
      --hash-radius 0.5 --limit 400 --tag _ex --runs "$sd/sl_runs" || echo "failed $qs $st"
  done
done
echo d2t done
