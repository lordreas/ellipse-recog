#!/usr/bin/env bash
# Night 2026-11-24, agent objects: tune runs of the CUDA triples with object landmarks (road centre-line points),
# alone, mixed into the triples, or in the count set only (scripts/aerial/run.py, as ft_runs.sh of 2026-11-23).
#   bash scripts/aerial/ob_runs.sh <size> <name> <config>   size: F (flight area, 1.27 km2) or a half width in km;
#   config: path under configs/aerial without .toml, e.g. ft/c64_h25_f10n10 or ob/c64_h25_f10n10_p180
# Env: VARIANT (query points of the triples, default d_harris05_d5k_ow4_z19), MAPV (map points, default
# d_harris05_d5k_z19), MAPDIR (map directions, default harris05_d5k_ow4; 'self' for unions), CVAR (count set),
# STRIPS (default "0"), NIM (not-in-map radius). Run ids: ob-tune-<F|B<km>km>-<name>-s<strip>.
set -uo pipefail
cd "$(dirname "$0")/../.."
LOCK=/home/leonard/git/ellipse-recog/scripts/tools/gpu_lock.sh
PY="env -u PYTHONPATH OMP_NUM_THREADS=3 nice -n 10 uv run python"
V=${VARIANT:-d_harris05_d5k_ow4_z19}
MD=${MAPDIR:-harris05_d5k_ow4}
MV=${MAPV:-d_harris05_d5k_z19}
K=$1; NAME=$2; C=$3
if [ "$K" = F ]; then
  MAP=sat_$MV; HALF=650; SZ=F
else
  MAP=big_$MV; HALF=$(python3 -c "print(int(float('$K') * 1000))"); SZ=B${K}km
fi
for ST in ${STRIPS:-0}; do
  RID=ob-tune-$SZ-$NAME-s$ST
  $LOCK shared scripts/tools/mem_run.sh 10 $PY scripts/aerial/run.py --part tune --every 1 --debug 20 --variant $V \
    --run-id $RID --map $MAP --half $HALF --config configs/aerial/$C.toml --strip $ST --gpu-gb 5 \
    --backend cuda_tri ${SEL:---map-select cap_random:0.2} --map-dir $MD ${CVAR:+--count-variant $CVAR} \
    ${NIM:+--notinmap-radius $NIM} > /home/leonard/git/ellipse-recog/data/work/demos/aerial/logs/$RID.log 2>&1 \
    || echo "FAILED $RID"
  env -u PYTHONPATH uv run python - "$RID" <<'EOF'
import sys, pandas as pd
r = sys.argv[1]
d = pd.read_csv(f'/home/leonard/git/ellipse-recog/data/work/demos/aerial/results/{r}.csv')
print(f"{r}: queries {len(d)}, found {int(d.found.sum())}, near {int(d.near.sum())}, wrong place "
      f"{int(d.wrong_place.sum())}, answered {int(d.answered.sum())}, true group first {int((d.true_rank == 0).sum())}, "
      f"true group in list {int((d.true_rank >= 0).sum())}, engine ms median {d.engine_ms.median():.0f}", flush=True)
EOF
done
