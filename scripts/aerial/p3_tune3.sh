#!/usr/bin/env bash
# Part 3, TUNE part: denser Harris corners and the radii of the CUDA triples (ratio 1.5 / 2, eps 0.01 / 0.001).
set -uo pipefail
cd "$(dirname "$0")/../.."
LOCK=/home/leonard/git/ellipse-recog/scripts/tools/gpu_lock.sh
PY="env -u PYTHONPATH OMP_NUM_THREADS=2 nice -n 10 uv run python"
S="$LOCK shared scripts/tools/mem_run.sh 10 $PY scripts/aerial/sweep.py"
B="--base configs/aerial/sat_tri3d_known.toml --half 650 --tag p3 --backend cuda_tri --map-select cap_random:0.2"
D="extra.nfa_ratio=2,1.5 extra.nfa_eps=0.01,0.001"
for V in d_harris05_d8k d_harris05_d12k; do
  for ST in 0 3; do
    $S $B --variant $V --map sat_$V --strip $ST --set $D
  done
done
for ST in 0 3; do
  $S $B --variant d_harris05_d5k --map sat_d_harris05_d5k --strip $ST --tag p3r \
     --set count_radius=2,3 hash_radius=1.5,2 extra.nfa_ratio=1.5 extra.nfa_eps=0.01
done
