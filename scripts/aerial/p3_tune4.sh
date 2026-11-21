#!/usr/bin/env bash
# Part 3, TUNE part, Harris 5,000 per km2: count and lookup radii, the not-in-map test, and the 2D quads as control.
set -uo pipefail
cd "$(dirname "$0")/../.."
LOCK=/home/leonard/git/ellipse-recog/scripts/tools/gpu_lock.sh
PY="env -u PYTHONPATH OMP_NUM_THREADS=2 nice -n 10 uv run python"
S="$LOCK shared scripts/tools/mem_run.sh 10 $PY scripts/aerial/sweep.py"
V=d_harris05_d5k
B="--base configs/aerial/sat_tri3d_known.toml --variant $V --map sat_$V --half 650 --backend cuda_tri --map-select cap_random:0.2"
for ST in 0 3; do
  $S $B --strip $ST --tag p3r2 --set count_radius=1.5,2 hash_radius=2.5 extra.nfa_ratio=1.5 extra.nfa_eps=0.01
  $S $B --strip $ST --tag p3r2 --set count_radius=1.5 hash_radius=2 extra.nfa_ratio=1.5 extra.nfa_eps=0.01
  $S $B --strip $ST --tag p3n --set count_radius=2 hash_radius=2 extra.nfa_ratio=1.5 extra.nfa_eps=0.01,0.001 \
     --notinmap-radius 150
  $S --base configs/aerial/sat_quad_known.toml --variant $V --map sat_$V --half 650 --strip $ST --tag p3q \
     --set extra.nfa_ratio=1.5 extra.nfa_eps=0.01,0.001
done
