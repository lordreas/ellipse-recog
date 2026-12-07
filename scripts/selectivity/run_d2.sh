#!/usr/bin/env bash
# Design D2 with rule A (request of the lead, 2026-12-07): own-map statistics with D2, the missing D2 runs, the table.
set -euo pipefail
cd "$(dirname "$0")"
main="${MAIN_CHECKOUT:-/home/leonard/git/ellipse-recog}"
sd="$main/data/work/demos/selectivity"
V="member=65536+ccap=16384+code=24"
./job.sh d2_codes_k cpu map_attrs.py sl_steps --qset k13 --steps x100
./job.sh d2_codes_n cpu map_attrs.py sl_steps --qset n0526 --steps x100
for qs in k13 n0526; do
  [ -f "$sd/null/${qs}_D2.npz" ] || ./job.sh "d2_null_$qs" gpu d2.py nullstat --qset "$qs"
done
run() {
  ./job.sh "d2_$1_$2" gpu scale_lookup/bench.py run --qset "$1" --step "$2" --variants "$V" \
    --hash-radius 0.5 --tag _g05 --runs "$sd/sl_runs" || echo "failed $1 $2"
}
for st in own 100 x100 30 10; do run k13 "$st"; done
for st in x100 30 10; do run n0526 "$st"; done
./job.sh d2_table cpu d2.py table
cat "$sd/logs/d2_table.log"
echo d2 done
