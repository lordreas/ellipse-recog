#!/usr/bin/env bash
# Night 2026-11-23, agent features: tune runs of the CUDA triples with and without the edge directions.
#   bash scripts/aerial/ft_runs.sh <size> <config...>        size: F (flight area, 1.27 km2) or a half width in km
#   e.g. bash scripts/aerial/ft_runs.sh 5 c64 c64_f10n10      (configs/aerial/ft/<config>.toml; single images and strips)
# Run ids: ft-tune-<F|B<km>km>-<config>-s<0|3>. Env: VARIANT (query points, default d_harris05_d5k_ow4_z19),
# MAPDIR (map directions, default harris05_d5k_ow4), MAPV (map points), CVAR (count set), STRIPS (default "0 3"),
# TAG (run-id suffix).
set -uo pipefail
cd "$(dirname "$0")/../.."
LOCK=/home/leonard/git/ellipse-recog/scripts/tools/gpu_lock.sh
PY="env -u PYTHONPATH OMP_NUM_THREADS=2 nice -n 10 uv run python"
V=${VARIANT:-d_harris05_d5k_ow4_z19}
MD=${MAPDIR:-harris05_d5k_ow4}
MV=${MAPV:-d_harris05_d5k_z19}       # map variant (points); its directions come from MD
K=$1
shift
if [ "$K" = F ]; then
  MAP=sat_$MV; HALF=650; SZ=F
else
  MAP=big_$MV; HALF=$(python3 -c "print(int(float('$K') * 1000))"); SZ=B${K}km
fi
for C in "$@"; do
  for ST in ${STRIPS:-0 3}; do
    RID=ft-tune-$SZ-$C${TAG:-}-s$ST
    $LOCK shared scripts/tools/mem_run.sh 10 $PY scripts/aerial/run.py --part tune --every 1 --debug 20 --variant $V \
      --run-id $RID --map $MAP --half $HALF --config configs/aerial/ft/$C.toml --strip $ST \
      --backend cuda_tri ${SEL:---map-select cap_random:0.2} ${MAPTAKE:+--map-take $MAPTAKE} --map-dir $MD ${CVAR:+--count-variant $CVAR} ${CMV:+--count-map-variant $CMV} ${NIM:+--notinmap-radius $NIM} ${SORACLE:+--strip-oracle} > /dev/null 2>&1 \
      || echo "FAILED $RID"
  done
done
