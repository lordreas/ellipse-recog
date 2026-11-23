#!/usr/bin/env bash
# The rest of the night's queue (brief "pieces"; tune part only), after the given processes end:
# fill the second-pass pieces at 2,460 km2 that were skipped (none expected), then the 2,048-bin single-image run and
# the runs without direction (scripts/aerial/pc_chain_late.sh).
#   bash scripts/aerial/pc_chain_rest.sh <pid> [<pid> ...]
set -uo pipefail
cd "$(dirname "$0")/../.."
export BOREAS_ROOT=${BOREAS_ROOT:-/home/leonard/git/ellipse-recog/data/boreas}
export WORK_ROOT=${WORK_ROOT:-/home/leonard/git/ellipse-recog/data/work}
for p in "$@"; do tail --pid="$p" -f /dev/null; done
LOCK=/home/leonard/git/ellipse-recog/scripts/tools/gpu_lock.sh
L=$WORK_ROOT/demos/aerial/pieces_logs
PY="env -u PYTHONPATH OMP_NUM_THREADS=8 nice -n 10 uv run python"
DOPT="--map-dir harris05_d5k_ow4 --qvariant d_harris05_d5k_ow4_z19 --count-variant d_harris05_d12k_ow4_z19"
GEO="--half 24800 --size 5000 --overlap 200 --B 512 --order stable --piece-dirs"
$LOCK shared scripts/tools/mem_run.sh 10 $PY scripts/aerial/pc_run.py --tag h24800_p5o200_dircd12k_b512 $GEO --strips 0 \
  --config configs/aerial/ft/c64_f10n10.toml $DOPT >> "$L/h24800_p5o200_dircd12k_b512.log" 2>&1 || echo "FAILED fill s0"
$LOCK shared scripts/tools/mem_run.sh 10 $PY scripts/aerial/pc_run.py --tag h24800_p5o200_dircd12kq4k_b512 $GEO --strips 3 \
  --config configs/aerial/ft/c64_q4k_f10n10.toml $DOPT >> "$L/h24800_p5o200_dircd12kq4k_b512.log" 2>&1 || echo "FAILED fill s3"
bash scripts/aerial/pc_chain_late.sh
