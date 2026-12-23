#!/usr/bin/env bash
# Split counts on the locked sets (docs/fp_audit.md): computed after the rule was fixed on the development sets.
set -u
cd "$(dirname "$0")/../.."
run() { scripts/tools/gpu_lock.sh shared scripts/tools/mem_run.sh 10 env -u PYTHONPATH uv run python scripts/fp_audit/objcount.py "$@"; }
run lcdev DCC03 --data mulran
run lcacc 08 --data kitti --frame 913
for k in rt_l1204_map rt_l0806_map rt_l0718_map rt_farm_map rt_freeway_map; do
  [ -f data/work/demos/fp_audit/obj/${k}_views.npz ] || run views "$k"
  run queries "$k"
done
run accviews rt_l1204_map
run accqueries rt_l1204_map --sample 2000
run devqueries --test
for s in 00 02 05 06 08; do run lcdev "$s" --data kitti; done
