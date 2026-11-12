#!/bin/bash
# Baseline B: OKVIS2-X's own multi-session place recognition (DBoW2 retrieval of a map keyframe + 3D-2D RANSAC
# verification, per frame) on sequence SEQ, with the final maps (final_map.g2o) of all other sequences loaded as
# components. Output: data/work/demos/euroc/okvis_mspr/<SEQ>/ (recognitions.csv, components.csv, trajectory, timers).
# Usage: scripts/okvis/baseline_okvis_run.sh SEQ
set -e
SEQ=$1
REPO=$(cd "$(dirname "$0")/../.." && pwd)
CFG=$REPO/external/okvis2-x/config/euroc/okvis2-export.yaml
BIN=$REPO/external/okvis2-x/build/minimal/okvis_app_export
OUT=$REPO/data/work/demos/euroc/okvis_mspr/$SEQ
ALL="MH_01_easy MH_02_easy MH_03_medium MH_04_difficult MH_05_difficult V1_01_easy V1_02_medium V1_03_difficult V2_01_easy V2_02_medium V2_03_difficult"
COMP=()
for s in $ALL; do
  [ "$s" == "$SEQ" ] && continue
  COMP+=("$REPO/data/work/demos/euroc/okvis/$s/raw/final_map.g2o")
done
mkdir -p "$OUT"
cd "$OUT"
export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 MKL_NUM_THREADS=2
/usr/bin/time -v "$BIN" "$CFG" "$REPO/data/datasets/euroc/$SEQ/mav0" "$OUT" 10 "${COMP[@]}" > "$OUT/okvis.log" 2>&1
echo "$SEQ done"
