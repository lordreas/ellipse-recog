#!/usr/bin/env bash
# Build TreeLoc++ (unchanged) and the frame exporter; export the tree observations of the bundled
# Wild-Places Venman V03/V04 data for the intra and the inter configuration of TreeLoc++.
set -euo pipefail
REPO=$(cd "$(dirname "$0")/../.." && pwd)
F=$REPO/data/work/demos/forest
SRC=$F/ext/TreeLoc-plusplus
cmake -S "$SRC" -B "$F/build/treelocpp" -DCMAKE_BUILD_TYPE=Release > /dev/null
cmake --build "$F/build/treelocpp" -j6 > /dev/null
g++ -O2 -std=c++17 -I"$SRC/include" -I/usr/include/eigen3 "$REPO/scripts/forest/export_frames.cpp" \
    "$F/build/treelocpp/libtreelocpp.a" -o "$F/build/export_frames"
cd "$SRC"
for seq in V03 V04; do
  "$F/build/export_frames" config/inter_v03_v04.yaml data/Wild_$seq "$F/frames/inter/$seq"
  "$F/build/export_frames" config/full_v03.yaml data/Wild_$seq "$F/frames/intra/$seq"
  "$F/build/export_frames" "$REPO/configs/forest/inter_noaug.yaml" data/Wild_$seq "$F/frames/inter_noaug/$seq"
  "$F/build/export_frames" "$REPO/configs/forest/intra_noaug.yaml" data/Wild_$seq "$F/frames/intra_noaug/$seq"
done
