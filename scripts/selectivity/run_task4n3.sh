#!/usr/bin/env bash
# Follow-up of the lead (2026-12-07): the candidate test with deeper or full reads (no cell cap, cell caps 16,384 and
# 8,192) on n0526 at 100 km, then the own map, then k13 at 100 km. Shared GPU lock (counts first). One job at a time.
set -euo pipefail
cd "$(dirname "$0")"
main="${MAIN_CHECKOUT:-/home/leonard/git/ellipse-recog}"
sd="$main/data/work/demos/selectivity"
run() {  # qset step variants
  ./job.sh "sl_$1_$2_g05b" gpu scale_lookup/bench.py run --qset "$1" --step "$2" --variants "$3" \
    --hash-radius 0.5 --tag _g05 --runs "$sd/sl_runs" || echo "failed $1 $2"
}
run n0526 100 "member=65536+code=24,member=65536+type+code=21,member=65536+ccap=16384+code=24,member=65536+ccap=8192+code=24"
run n0526 own "member=65536+code=24,member=65536+ccap=16384+code=24"
run k13 100 "member=65536+code=24,member=65536+ccap=16384+code=24"
echo task4n3 done
