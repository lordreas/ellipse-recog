#!/usr/bin/env bash
# Part 3, TUNE part: the 2D quads as control on two more landmark sets (Harris 3,000 and 8,000 per km2), part-2 quad
# values, decision ratio 1.5 and 2 (eps 0.01); Harris 5,000 is in p3_tune4.sh.
set -uo pipefail
cd "$(dirname "$0")/../.."
LOCK=/home/leonard/git/ellipse-recog/scripts/tools/gpu_lock.sh
PY="env -u PYTHONPATH OMP_NUM_THREADS=2 nice -n 10 uv run python"
S="$LOCK shared scripts/tools/mem_run.sh 10 $PY scripts/aerial/sweep.py"
for V in d_harris05 d_harris05_d8k; do
  for ST in 0 3; do
    $S --base configs/aerial/sat_quad_known.toml --variant $V --map sat_$V --half 650 --strip $ST --tag p3q \
       --set extra.nfa_ratio=1.5,2 extra.nfa_eps=0.01
  done
done
