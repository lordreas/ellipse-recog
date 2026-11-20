#!/usr/bin/env bash
# Decision values on the TUNE part (satellite map, roof centroids): ratio rule and eps for every tuple family,
# single images (strip 0) and strips of 7 images (strip 3).
set -uo pipefail
cd "$(dirname "$0")/../.."
LOCK=/home/leonard/git/ellipse-recog/scripts/tools/gpu_lock.sh
PY="env -u PYTHONPATH OMP_NUM_THREADS=2 nice -n 10 uv run python"
S="$LOCK shared scripts/tools/mem_run.sh 10 $PY scripts/aerial/sweep.py"
V=seg_roof30
D="extra.nfa_ratio=1.5,2 extra.nfa_eps=0.01,0.001"
for ST in 0 3; do
  $S --base configs/aerial/sat_quad_known.toml --variant $V --map sat_$V --half 650 --strip $ST --tag dec --set $D
  $S --base configs/aerial/sat_tri3d_known.toml --variant $V --map sat_$V --half 650 --strip $ST --tag dec --set $D \
     --backend cuda_tri --map-select cap_random:0.2
  $S --base configs/aerial/sat_tri2d_known.toml --variant $V --map sat_$V --half 650 --strip $ST --tag dec --set $D
done
