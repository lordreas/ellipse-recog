#!/usr/bin/env bash
# Part 3, TUNE part, flight-area satellite map: the CUDA triples (aerial reference) with the new landmark sets,
# decision ratio 3 / 2 / 1.5 and eps 0.01 / 0.001; other values as frozen in part 2.
set -uo pipefail
cd "$(dirname "$0")/../.."
LOCK=/home/leonard/git/ellipse-recog/scripts/tools/gpu_lock.sh
PY="env -u PYTHONPATH OMP_NUM_THREADS=2 nice -n 10 uv run python"
S="$LOCK shared scripts/tools/mem_run.sh 10 $PY scripts/aerial/sweep.py"
for V in ${VARIANTS:-d_lsd025_j d_harris05 u_roof_lsdm d_lsd025_m seg_roof30}; do
  for ST in 0 3; do
    $S --base configs/aerial/sat_tri3d_known.toml --variant $V --map sat_$V --half 650 --strip $ST --tag p3 \
       --backend cuda_tri --map-select cap_random:0.2 --set extra.nfa_ratio=3,2,1.5 extra.nfa_eps=0.01,0.001
  done
done
