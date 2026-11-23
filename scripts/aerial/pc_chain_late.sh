#!/usr/bin/env bash
# After the dense-count chain (brief "pieces"; tune part only):
# 1. 2,460 km2, dense count, single images, 2,048 bins per piece (lead's request: how far "true group among the
#    verified groups" rises beyond the 512 bins);
# 2. the runs without direction (pc_chain_nodir.sh: 625 km2 at 2 m and 1.5 m, 2,460 km2 at 1.5 m).
#   bash scripts/aerial/pc_chain_late.sh [pid to wait for]
set -uo pipefail
cd "$(dirname "$0")/../.."
export BOREAS_ROOT=${BOREAS_ROOT:-/home/leonard/git/ellipse-recog/data/boreas}
export WORK_ROOT=${WORK_ROOT:-/home/leonard/git/ellipse-recog/data/work}
[ $# -ge 1 ] && tail --pid="$1" -f /dev/null
LOCK=/home/leonard/git/ellipse-recog/scripts/tools/gpu_lock.sh
L=$WORK_ROOT/demos/aerial/pieces_logs
PY="env -u PYTHONPATH OMP_NUM_THREADS=8 nice -n 10 uv run python"
DOPT="--map-dir harris05_d5k_ow4 --qvariant d_harris05_d5k_ow4_z19 --count-variant d_harris05_d12k_ow4_z19"
$LOCK shared scripts/tools/mem_run.sh 10 $PY scripts/aerial/pc_run.py --tag h24800_p5o200_dircd12k_b2048 --half 24800 \
  --size 5000 --overlap 200 --B 2048 --order stable --strips 0 --config configs/aerial/ft/c64_f10n10.toml $DOPT \
  --piece-dirs >> "$L/h24800_p5o200_dircd12k_b2048.log" 2>&1 || echo "FAILED b2048"
bash scripts/aerial/pc_chain_nodir.sh
