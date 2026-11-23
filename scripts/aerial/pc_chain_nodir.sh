#!/usr/bin/env bash
# Piece runs WITHOUT direction (brief "pieces", steps 4 and 5; tune part only):
#   bash scripts/aerial/pc_chain_nodir.sh [pid to wait for]
# 625 km2 (25 pieces), tolerance 2 m and 1.5 m, 512 bins per piece; 2,460 km2 (100 pieces with 200 m overlap),
# tolerance 1.5 m, 128 bins per piece.
set -uo pipefail
cd "$(dirname "$0")/../.."
export BOREAS_ROOT=${BOREAS_ROOT:-/home/leonard/git/ellipse-recog/data/boreas}
export WORK_ROOT=${WORK_ROOT:-/home/leonard/git/ellipse-recog/data/work}
[ $# -ge 1 ] && tail --pid="$1" -f /dev/null
LOCK=/home/leonard/git/ellipse-recog/scripts/tools/gpu_lock.sh
L=$WORK_ROOT/demos/aerial/pieces_logs
PY="env -u PYTHONPATH OMP_NUM_THREADS=8 nice -n 10 uv run python"
CFG=configs/aerial/p3_final/tri_harris5k_cap64m.toml
CFG15=configs/aerial/p3_final/tri_harris5k_cap64m_h15.toml
run() {
  local tag=$1; shift
  $LOCK shared scripts/tools/mem_run.sh 10 $PY scripts/aerial/pc_run.py --tag "$tag" "$@" > "$L/$tag.log" 2>&1 \
    || echo "FAILED $tag"
}
run h12500_p5_b512 --half 12500 --size 5000 --B 512 --order stable --strips 0 3 --config $CFG
run h12500_p5_b512_h15 --half 12500 --size 5000 --B 512 --order stable --strips 0 3 --config $CFG15
run h24800_p5o200_b128_h15 --half 24800 --size 5000 --overlap 200 --B 128 --order stable --strips 0 3 --config $CFG15
