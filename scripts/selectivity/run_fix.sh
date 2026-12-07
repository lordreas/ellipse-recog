#!/usr/bin/env bash
# Correction of the part-code frame (docs/tuple_selectivity.md section 4.7): part codes with the placement yaw
# (map_attrs_v2), joint-map codes (bench_codes_v2), the runs with the code test again. Starts after run_s2.sh.
# One job at a time.
set -uo pipefail
cd "$(dirname "$0")"
main="${MAIN_CHECKOUT:-/home/leonard/git/ellipse-recog}"
sd="$main/data/work/demos/selectivity"
while pgrep -f run_s2.sh > /dev/null; do sleep 60; done
SUB="--lookup inplace:fmt=f32,sub=1 --gpu-gb 8"
S35="member=65536+ccap=512+code=24+ck,member=65536+ccap=2048+code=24+ck"
S345="member=65536+ccap=512+code=24+ck,member=65536+ccap=1024+code=24+ck,member=65536+ccap=2048+code=24+ck"
# k13: parts of the 30 and 10 km steps (the 100 km parts are done by run_s2.sh), codes, runs
for st in 30 10; do ./job.sh "fix_kparts_$st" gpu map_attrs.py parts --step "$st" --workers 2; done
./job.sh fix_ksteps cpu map_attrs.py sl_steps --qset k13 --steps 10,30,100,x100 --out bench_codes_v2
for st in 30 10; do
  ./job.sh "fix_k13_$st" gpux scale_lookup/bench.py run --qset k13 --step "$st" --variants "$S35" $SUB --tag _s_v2 \
    --codes "$sd/bench_codes_v2" --runs "$sd/sl_runs" || echo "failed k13 $st"
done
# NCLT: parts with the placement yaw (about 2.5 h), codes, runs
while [ ! -f "$sd/map_attrs_v2/.nclt_done" ]; do sleep 60; done     # run_fix_nparts.sh (started apart, 2026-12-07)
./job.sh fix_nsteps cpu map_attrs.py sl_steps --qset n0526 --steps 10,30,100,x100 --out bench_codes_v2
./job.sh fix_n0526_100 gpux scale_lookup/bench.py run --qset n0526 --step 100 --variants "$S345" $SUB --tag _s_v2 \
  --codes "$sd/bench_codes_v2" --runs "$sd/sl_runs" || echo "failed n0526 100"
./job.sh fix_n0526_100c gpu scale_lookup/bench.py run --qset n0526 --step 100 \
  --variants "member=65536+code=24,member=65536+ccap=16384+code=24" --hash-radius 0.5 --tag _g05_v2 \
  --codes "$sd/bench_codes_v2" --runs "$sd/sl_runs" || echo "failed n0526 100 ceiling"
for st in 30 10; do
  ./job.sh "fix_n0526_$st" gpux scale_lookup/bench.py run --qset n0526 --step "$st" --variants "$S35" $SUB --tag _s_v2 \
    --codes "$sd/bench_codes_v2" --runs "$sd/sl_runs" || echo "failed n0526 $st"
done
echo fix done
