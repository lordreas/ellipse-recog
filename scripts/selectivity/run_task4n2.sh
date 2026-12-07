#!/usr/bin/env bash
# Task 4, decisive runs of the lead (2026-12-07): the bounded lookup of scale-lookup (member=65536+ccap=4096, 1.0 m grid
# = --hash-radius 0.5, tag _g05) with and without the type + shape-code test, all queries of the set.
# Order: n0526 100 km, own; k13 100 km, own; then n0526 30 and 10. One job at a time; exclusive GPU lock for the runs.
set -euo pipefail
cd "$(dirname "$0")"
main="${MAIN_CHECKOUT:-/home/leonard/git/ellipse-recog}"
sd="$main/data/work/demos/selectivity"
A="member=65536+ccap=4096"
VN="$A,$A+type+code=21,$A+code=24"
VK="$A,$A+type+code=21"
run() {  # qset step variants
  ./job.sh "sl_$1_$2_g05" gpux scale_lookup/bench.py run --qset "$1" --step "$2" --variants "$3" \
    --hash-radius 0.5 --tag _g05 --runs "$sd/sl_runs" || echo "failed $1 $2"
}
./job.sh map_attrs_nparts_100 gpu map_attrs.py parts --plan nclt0204/all --step 100 --workers 2
[ -f "$sd/map_attrs/sl_own_n0526.npz" ] || ./job.sh map_attrs_sl_own_n gpu map_attrs.py sl_own --qset n0526
./job.sh map_attrs_sl_steps_n cpu map_attrs.py sl_steps --qset n0526 --steps own,100
run n0526 100 "$VN"
run n0526 own "$VN"
run k13 100 "$VK"
run k13 own "$VK"
echo "first part done"
for st in 30 10; do ./job.sh "map_attrs_nparts_$st" gpu map_attrs.py parts --plan nclt0204/all --step "$st" --workers 2; done
./job.sh map_attrs_sl_steps_n2 cpu map_attrs.py sl_steps --qset n0526 --steps own,10,30,100
run n0526 30 "$VK"
run n0526 10 "$VK"
echo task4n2 done
