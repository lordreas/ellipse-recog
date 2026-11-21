#!/usr/bin/env bash
# Part 3, FROZEN aerial reference: Harris corners (0.5 m, 5,000 per km2) and the CUDA triples
# (configs/aerial/p3_final/tri_harris5k.toml); 2D quads as the control (configs/aerial/p3_final/quad_harris5k.toml).
#   PART=report bash scripts/aerial/p3_final.sh flight        # flight-area map (1.27 km2), with the not-in-map test
#   PART=report bash scripts/aerial/p3_final.sh big 2.5 5     # real larger maps (+-2.5 km, +-5 km; zoom-19 tiles)
set -uo pipefail
cd "$(dirname "$0")/../.."
LOCK=/home/leonard/git/ellipse-recog/scripts/tools/gpu_lock.sh
PY="env -u PYTHONPATH OMP_NUM_THREADS=2 nice -n 10 uv run python"
PART=${PART:-tune}
WHAT=${1:-flight}
shift || true
T=configs/aerial/p3_final/tri_harris5k.toml
Q=configs/aerial/p3_final/quad_harris5k.toml
V=${VARIANT:-d_harris05_d5k_z19}
run() { $LOCK shared scripts/tools/mem_run.sh ${MEM:-14} $PY scripts/aerial/run.py --part $PART --every 1 --debug 20 \
        --variant $V "$@" > /dev/null 2>&1 || echo "FAILED $*"; }
CUDA="--backend cuda_tri --map-select cap_random:0.2"
if [ "$WHAT" = flight ]; then
  for ST in 0 3; do
    run --run-id aerial-$PART-H-tri-s$ST --map sat_$V --half 650 --config $T --strip $ST $CUDA
    run --run-id aerial-$PART-H-tri-s$ST-nim --map sat_$V --half 650 --config $T --strip $ST $CUDA --notinmap-radius 150
    run --run-id aerial-$PART-H-quad-s$ST --map sat_$V --half 650 --config $Q --strip $ST
    run --run-id aerial-$PART-H-quad-s$ST-nim --map sat_$V --half 650 --config $Q --strip $ST --notinmap-radius 150
  done
fi
if [ "$WHAT" = big ]; then                 # real larger maps; the map variant reads the zoom-19 chunks of the download
  for K in "$@"; do
    HALF=$(python3 -c "print(int(float('$K') * 1000))")
    for ST in 0 3; do
      run --run-id aerial-$PART-B${K}km-tri-s$ST --map big_$V --half $HALF --config $T --strip $ST $CUDA
    done
  done
fi
env -u PYTHONPATH uv run python scripts/aerial/summary.py "aerial-$PART-H-*" "aerial-$PART-B*km-*"
