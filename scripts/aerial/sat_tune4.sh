#!/usr/bin/env bash
# Unknown scale (query x log-uniform factor in [0.5, 2], no prior) on the TUNE part: quads and 2D shape triples,
# single images and strips, ratio 1.5, eps 0.01 / 0.001, with the not-in-map test.
set -uo pipefail
cd "$(dirname "$0")/../.."
LOCK=/home/leonard/git/ellipse-recog/scripts/tools/gpu_lock.sh
PY="env -u PYTHONPATH OMP_NUM_THREADS=2 nice -n 10 uv run python"
S="$LOCK shared scripts/tools/mem_run.sh 10 $PY scripts/aerial/sweep.py"
V=seg_roof30
D="extra.nfa_ratio=1.5 extra.nfa_eps=0.01,0.001"
for ST in 0 3; do
  for B in sat_quad_unknown sat_tri2d_unknown; do
    $S --base configs/aerial/$B.toml --variant $V --map sat_$V --half 650 --strip $ST --tag dec --set $D
    $S --base configs/aerial/$B.toml --variant $V --map sat_$V --half 650 --strip $ST --tag dec --set $D --notinmap-radius 150
  done
done
