#!/usr/bin/env bash
# Final engine runs with the configs frozen on the tune part (building map). PART=tune or PART=report.
#   PART=report bash scripts/aerial/runs_final.sh
set -euo pipefail
cd "$(dirname "$0")/../.."
export WORK_ROOT=${WORK_ROOT:-/home/leonard/git/ellipse-recog/data/work}
LOCK=/home/leonard/git/ellipse-recog/scripts/tools/gpu_lock.sh
PY="env -u PYTHONPATH OMP_NUM_THREADS=2 nice -n 10 uv run python"
MEM="scripts/tools/mem_run.sh"
PART=${PART:-tune}
TAG=${TAG:-}
K=configs/aerial/e2d_known_d.toml
U=configs/aerial/e2d_unknown_d.toml
run() { $LOCK shared $MEM 12 $PY scripts/aerial/run.py --part $PART --every 1 --debug 20 "$@" > /dev/null 2>&1 || echo "FAILED $*"; }
# (A) single images: roof corners (CLIP roof class) against footprint vertices
run --run-id aerial-$PART$TAG-A-known-1km --map msbc --half 500 --variant cor_roofc --config $K
run --run-id aerial-$PART$TAG-A-unknown-1km --map msbc --half 500 --variant cor_roofc --config $U
run --run-id aerial-$PART$TAG-A-known-5km --map msbc --half 2500 --variant cor_roofc --config $K
run --run-id aerial-$PART$TAG-A-known-25km --map msbc --half 12500 --variant cor_roofc --config $K
run --run-id aerial-$PART$TAG-A-known-5km-notinmap --map msbc --half 2500 --variant cor_roofc --config $K --exclude-flight
# (B) strips of 7 images (15 s) joined by image-to-image motion: roof centroids against footprint centroids
run --run-id aerial-$PART$TAG-B-known-1km --map msb --half 500 --variant seg_roof30 --config $K --strip 3
run --run-id aerial-$PART$TAG-B-unknown-1km --map msb --half 500 --variant seg_roof30 --config $U --strip 3
run --run-id aerial-$PART$TAG-B-known-5km --map msb --half 2500 --variant seg_roof30 --config $K --strip 3
run --run-id aerial-$PART$TAG-B-known-100km --map msb --half 50000 --variant seg_roof30 --config $K --strip 3
run --run-id aerial-$PART$TAG-B-known-5km-notinmap --map msb --half 2500 --variant seg_roof30 --config $K --strip 3 --exclude-flight
env -u PYTHONPATH uv run python scripts/aerial/summary.py "aerial-$PART$TAG-A-*" "aerial-$PART$TAG-B-*"
