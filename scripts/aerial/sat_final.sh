#!/usr/bin/env bash
# Satellite map, FROZEN configs (configs/aerial/sat_final/), one run per row: PART=tune or PART=report.
#   PART=report bash scripts/aerial/sat_final.sh [map|distract|mixed]
# Landmarks: roof centroids (seg_roof30) in the drone images and in the satellite mosaic (same detector).
set -uo pipefail
cd "$(dirname "$0")/../.."
LOCK=/home/leonard/git/ellipse-recog/scripts/tools/gpu_lock.sh
PY="env -u PYTHONPATH OMP_NUM_THREADS=2 nice -n 10 uv run python"
PART=${PART:-tune}
WHAT=${1:-map}
C=configs/aerial/sat_final
V=seg_roof30
run() { $LOCK shared scripts/tools/mem_run.sh 14 $PY scripts/aerial/run.py --part $PART --every 1 --debug 20 \
        --variant $V "$@" > /dev/null 2>&1 || echo "FAILED $*"; }
fam() {  # family -> extra arguments
  case $1 in
    tri3d_known) echo "--backend cuda_tri --map-select cap_random:0.2" ;;
    *) echo "" ;;
  esac
}
if [ "$WHAT" = map ]; then
  for F in quad_known tri3d_known tri2d_known quad_unknown tri2d_unknown; do
    for ST in 0 3; do
      ID=aerial-$PART-S-$F-s$ST
      run --run-id $ID --map sat_$V --half 650 --config $C/sat_${F}_s$ST.toml --strip $ST $(fam $F)
      run --run-id $ID-nim --map sat_$V --half 650 --config $C/sat_${F}_s$ST.toml --strip $ST --notinmap-radius 150 $(fam $F)
    done
  done
fi
if [ "$WHAT" = distract ]; then           # cost and chance answers only (mirrored, turned copies of the real map)
  for K in 25 625 2500; do
    for F in tri3d_known quad_known tri2d_known; do
      run --run-id aerial-$PART-D$K-$F-s3 --map sat_$V --half 650 --config $C/sat_${F}_s3.toml --strip 3 \
          --distractors $K $(fam $F)
    done
  done
fi
if [ "$WHAT" = mixed ]; then             # satellite roofs inside the tiles, building footprints outside (50 x 50 km)
  for F in tri3d_known quad_known tri2d_known; do
    run --run-id aerial-$PART-M2500-$F-s3 --map mixsat_$V --half 25000 --config $C/sat_${F}_s3.toml --strip 3 $(fam $F)
  done
fi
env -u PYTHONPATH uv run python scripts/aerial/summary.py "aerial-$PART-S-*" "aerial-$PART-D*" "aerial-$PART-M*"
