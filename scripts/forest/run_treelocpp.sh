#!/usr/bin/env bash
# Run TreeLoc++ (unchanged binaries) on the inter-session pairs of the bundled Venman V03/V04 data, with the
# original and with the offset-corrected ground truth (map trajectory shifted, scripts/forest/make_shifted.py).
# Per-query rows go to runs/treelocpp/<name>_debug.csv (TREELOCPP_DEBUG_CSV), ranked pairs (also for queries
# without a true map frame) to runs/treelocpp/edges_<pair>/.
set -euo pipefail
REPO=$(cd "$(dirname "$0")/../.." && pwd)
F=$REPO/data/work/demos/forest
R=$F/runs/treelocpp
cd "$F/ext/TreeLoc-plusplus"
for name in tlpp_inter_q04_m03 tlpp_inter_q03_m04 tlpp_inter_q04_m03_shift tlpp_inter_q03_m04_shift; do
  rm -f "$R/${name}_debug.csv"
  TREELOCPP_DEBUG_CSV=$R/${name}_debug.csv /usr/bin/time -f "wall %e s, max RSS %M kB" \
    "$F/build/treelocpp/treelocpp_inter" "$REPO/configs/forest/$name.yaml" > "$R/$name.txt" 2> "$R/$name.err"
done
for i in 03 04; do
  rm -f "$R/tlpp_intra_v${i}_debug.csv"
  TREELOCPP_DEBUG_CSV=$R/tlpp_intra_v${i}_debug.csv /usr/bin/time -f "wall %e s, max RSS %M kB" \
    "$F/build/treelocpp/treelocpp_intra" "$REPO/configs/forest/tlpp_intra_v${i}.yaml" > "$R/tlpp_intra_v${i}.txt" 2> "$R/tlpp_intra_v${i}.err"
done
