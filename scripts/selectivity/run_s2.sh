#!/usr/bin/env bash
# Designs S1-S5 at 10 and 30 km (sub-cell layouts built at the load), then the part codes of the k13 100 km map in the
# joint-map frame (placement yaw; map_attrs_v2) and the k13 100 km runs of S3-S5 again with them. One job at a time.
set -euo pipefail
cd "$(dirname "$0")"
main="${MAIN_CHECKOUT:-/home/leonard/git/ellipse-recog}"
sd="$main/data/work/demos/selectivity"
VS="member=65536+ccap=256,member=65536+ccap=512,member=65536+ccap=512+code=24+ck,member=65536+ccap=1024+code=24+ck,member=65536+ccap=2048+code=24+ck"
for qs in k13 n0526; do
  for st in 30 10; do
    ./job.sh "s_${qs}_$st" gpux scale_lookup/bench.py run --qset "$qs" --step "$st" --variants "$VS" \
      --lookup inplace:fmt=f32,sub=1 --tag _s --gpu-gb 8 --runs "$sd/sl_runs" || echo "failed $qs $st"
  done
done
echo "steps done"
./job.sh map_attrs_v2_100 gpu map_attrs.py parts --step 100 --workers 2
mkdir -p "$sd/bench_codes_v2"
./job.sh map_attrs_v2_steps cpu map_attrs.py sl_steps --qset k13 --steps 100 --out bench_codes_v2
./job.sh s_k13_100_v2 gpux scale_lookup/bench.py run --qset k13 --step 100 \
  --variants "member=65536+ccap=512+code=24+ck,member=65536+ccap=2048+code=24+ck" \
  --lookup inplace:fmt=f32,sub=1 --tag _s_v2 --gpu-gb 8 --codes "$sd/bench_codes_v2" --runs "$sd/sl_runs" || echo "failed v2"
echo s2 done
