#!/usr/bin/env bash
# Task 4 on the second query set n0526 (NCLT 2012-05-26 against 2012-01-15, distractor parts of nclt0204/all with the
# NCLT values): map codes, joint-map codes, bench runs (exclusive GPU lock). One job at a time.
set -euo pipefail
cd "$(dirname "$0")"
main="${MAIN_CHECKOUT:-/home/leonard/git/ellipse-recog}"
sd="$main/data/work/demos/selectivity"
if [ ! -f "$sd/map_attrs/.parts_nclt_done" ]; then
  for st in 100 30 10; do ./job.sh "map_attrs_nparts_$st" gpu map_attrs.py parts --plan nclt0204/all --step "$st" --workers 2; done
  touch "$sd/map_attrs/.parts_nclt_done"
fi
[ -f "$sd/map_attrs/sl_own_n0526.npz" ] || ./job.sh map_attrs_sl_own_n gpu map_attrs.py sl_own --qset n0526
./job.sh map_attrs_sl_steps_n cpu map_attrs.py sl_steps --qset n0526 --steps own,10,30,100
for step in ${STEPS:-own 10 30 100}; do
  ./job.sh "sl_n0526_$step" gpux scale_lookup/bench.py run --qset n0526 --step "$step" --limit "${LIMIT:-400}" \
    --variants "${VARIANTS:-U,code=21,type,type+code=21}" --runs "$sd/sl_runs" || echo "failed $step"
done
echo task4n done
