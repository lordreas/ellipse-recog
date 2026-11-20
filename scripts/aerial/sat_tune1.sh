#!/usr/bin/env bash
# First comparison on the TUNE part, satellite map of the flight area: three tuple families x three landmark types,
# starting values (configs/aerial/sat_*.toml). Results: data/work/demos/aerial/results/aerial-tune-sat_*.csv
set -uo pipefail
cd "$(dirname "$0")/../.."
LOCK=/home/leonard/git/ellipse-recog/scripts/tools/gpu_lock.sh
PY="env -u PYTHONPATH OMP_NUM_THREADS=2 nice -n 10 uv run python"
S="$LOCK shared scripts/tools/mem_run.sh 10 $PY scripts/aerial/sweep.py"
for V in seg_roof30 cor_roofc kp_superpoint; do
  $S --base configs/aerial/sat_quad_known.toml --variant $V --map sat_$V --half 650
  $S --base configs/aerial/sat_tri3d_known.toml --variant $V --map sat_$V --half 650 --backend cuda_tri --map-select cap_random:0.2
  $S --base configs/aerial/sat_tri3d_known.toml --variant $V --map sat_$V --half 650
  $S --base configs/aerial/sat_tri2d_known.toml --variant $V --map sat_$V --half 650
done
