#!/usr/bin/env bash
# Diagnosis, engine runs and figures of the aerial demo (after scripts/aerial/run_all.sh has built the caches).
set -euo pipefail
cd "$(dirname "$0")/../.."
export WORK_ROOT=${WORK_ROOT:-/home/leonard/git/ellipse-recog/data/work}
LOCK=/home/leonard/git/ellipse-recog/scripts/tools/gpu_lock.sh
PY="env -u PYTHONPATH HF_HUB_OFFLINE=1 OMP_NUM_THREADS=2 nice -n 10 uv run python"
MEM="scripts/tools/mem_run.sh"
# CLIP class per segment (GPU)
$LOCK shared $MEM 8 $PY scripts/aerial/clip_segments.py
# truth offsets fitted on the tune part (writes demos/aerial/mount.json)
$MEM 4 $PY scripts/aerial/truth_offset.py --save
# found-again, chance, pose-search bound (tune part)
$MEM 6 $PY scripts/aerial/diag.py --map msb --part tune --every 1 --radius 3 --half 500 --bound \
    --variants seg_roof30 seg_roof60 seg_big seg_roof seg_tree
$MEM 6 $PY scripts/aerial/diag.py --map msbc --part tune --every 1 --radius 3 --half 500 --bound --variants cor_roof30 cor_roofc
# drone-to-drone repeatability (tune part)
$MEM 4 $PY scripts/aerial/repeat_drone.py --variants kp_superpoint kp_aliked kp_disk seg_roof30 seg_tree cor_roofc \
    --radius 3 --max-dist 80
# engine: frozen configs, tune and report parts
PART=tune bash scripts/aerial/runs_final.sh
PART=report bash scripts/aerial/runs_final.sh
# figures
$MEM 4 $PY scripts/aerial/fig_found_again.py

$MEM 4 $PY scripts/aerial/fig_track.py --run aerial-tune-A-known-1km aerial-report-A-known-1km --combine A-known-1km
$MEM 4 $PY scripts/aerial/fig_track.py --run aerial-tune-B-known-1km aerial-report-B-known-1km --combine B-known-1km
$MEM 4 $PY scripts/aerial/fig_track.py
$MEM 4 $PY scripts/aerial/fig_landmarks.py --frame 4241 --variants cor_roofc seg_roof30 --maps msbc msb
$MEM 4 $PY scripts/aerial/fig_query.py --run aerial-report-A-known-25km --frame 4241
$MEM 4 $PY scripts/aerial/fig_query.py --run aerial-report-B-known-1km --frame 4741
$MEM 4 $PY scripts/aerial/fig_query.py --run aerial-report-A-known-1km --frame 7716
$MEM 4 $PY scripts/aerial/fig_query.py --run aerial-report-A-known-1km --frame 7516
$MEM 4 $PY scripts/aerial/part_stats.py
