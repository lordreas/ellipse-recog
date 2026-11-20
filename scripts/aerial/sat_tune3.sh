#!/usr/bin/env bash
# Not-in-map test on the TUNE part (per query, the map without the landmarks within 150 m of the query's images):
# which eps keeps the wrong answers at zero (ratio rule 1.5).
set -uo pipefail
cd "$(dirname "$0")/../.."
LOCK=/home/leonard/git/ellipse-recog/scripts/tools/gpu_lock.sh
PY="env -u PYTHONPATH OMP_NUM_THREADS=2 nice -n 10 uv run python"
S="$LOCK shared scripts/tools/mem_run.sh 10 $PY scripts/aerial/sweep.py"
V=seg_roof30
D="extra.nfa_ratio=1.5 extra.nfa_eps=0.01,0.001"
N="--notinmap-radius 150"
$S --base configs/aerial/sat_quad_known.toml --variant $V --map sat_$V --half 650 --strip 3 --tag dec --set $D $N
for ST in 0 3; do
  $S --base configs/aerial/sat_tri3d_known.toml --variant $V --map sat_$V --half 650 --strip $ST --tag dec --set $D \
     --backend cuda_tri --map-select cap_random:0.2 $N
  $S --base configs/aerial/sat_tri2d_known.toml --variant $V --map sat_$V --half 650 --strip $ST --tag dec --set $D $N
done
