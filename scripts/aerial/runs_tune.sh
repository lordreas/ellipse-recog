#!/usr/bin/env bash
# Engine runs on the TUNE part with the configs chosen there (building map). One result file per run id.
set -euo pipefail
cd "$(dirname "$0")/../.."
export WORK_ROOT=${WORK_ROOT:-/home/leonard/git/ellipse-recog/data/work}
LOCK=/home/leonard/git/ellipse-recog/scripts/tools/gpu_lock.sh
PY="env -u PYTHONPATH OMP_NUM_THREADS=2 nice -n 10 uv run python"
MEM="scripts/tools/mem_run.sh"
PART=${PART:-tune}
K=configs/aerial/e2d_known_b.toml
U=configs/aerial/e2d_unknown_b.toml
run() { $LOCK shared $MEM 10 $PY scripts/aerial/run.py --part $PART --every 1 "$@" 2>&1 | grep -v Warn | tail -22 | grep -E '"run"|"found"|"near"|"wrong_place"|"refused"|"map_landmarks"|"map_mb_per_km2"|"true_group_top"|"engine_ms_median"|"landmarks_median"'; }
# single images, roof corners (CLIP roof class) against footprint vertices
run --run-id aerial-$PART-known-cor-1km --map msbc --half 500 --variant cor_roofc --config $K
run --run-id aerial-$PART-known-cor-5km --map msbc --half 2500 --variant cor_roofc --config $K
run --run-id aerial-$PART-unknown-cor-1km --map msbc --half 500 --variant cor_roofc --config $U
# single images and strips of 7 images, roof centroids against footprint centroids
run --run-id aerial-$PART-known-cen-1km --map msb --half 500 --variant seg_roof30 --config $K
run --run-id aerial-$PART-known-censtrip-1km --map msb --half 500 --variant seg_roof30 --config $K --strip 3
run --run-id aerial-$PART-known-censtrip-5km --map msb --half 2500 --variant seg_roof30 --config $K --strip 3
run --run-id aerial-$PART-unknown-censtrip-1km --map msb --half 500 --variant seg_roof30 --config $U --strip 3
run --run-id aerial-$PART-known-censtrip-100km --map msb --half 50000 --variant seg_roof30 --config $K --strip 3
# not in map: the 5 km maps without the flight area (every answer is a wrong place)
run --run-id aerial-$PART-known-cor-5km-notinmap --map msbc --half 2500 --variant cor_roofc --config $K --exclude-flight
run --run-id aerial-$PART-known-censtrip-5km-notinmap --map msb --half 2500 --variant seg_roof30 --config $K --strip 3 --exclude-flight
