#!/usr/bin/env bash
# Task 4: map codes (distractor parts of kitti00/all, the own map of the scale-lookup query set k13, the joint maps),
# then the size bench of scripts/scale_lookup/bench.py with the attr_filter variants (exclusive GPU lock).
# One job at a time.
set -euo pipefail
cd "$(dirname "$0")"
main="${MAIN_CHECKOUT:-/home/leonard/git/ellipse-recog}"
sd="$main/data/work/demos/selectivity"
if [ ! -f "$sd/map_attrs/.parts_done" ]; then
  for st in 100 30 10; do ./job.sh "map_attrs_parts_$st" gpu map_attrs.py parts --step "$st" --workers 2; done
  touch "$sd/map_attrs/.parts_done"
fi
[ -f "$sd/map_attrs/sl_own_k13.npz" ] || ./job.sh map_attrs_sl_own gpu map_attrs.py sl_own --qset k13
./job.sh map_attrs_sl_steps cpu map_attrs.py sl_steps --qset k13 --steps own,10,30,100
for step in ${STEPS:-own 10 30 100}; do
  ./job.sh "sl_k13_$step" gpux scale_lookup/bench.py run --qset k13 --step "$step" --limit "${LIMIT:-400}" \
    --variants "${VARIANTS:-U,code=21,code=24,type}" --runs "$sd/sl_runs" || echo "failed $step"
done
./job.sh sl_eval cpu scale_lookup/bench.py eval --qset k13 --runs "$sd/sl_runs"
echo task4 done
