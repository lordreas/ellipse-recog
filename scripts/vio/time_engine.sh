#!/bin/bash
# Timing of the EuRoC engine rows on the idle machine (one command): 20 windows per sequence, every map,
# per-stage times synchronised (extra.timed). Output raw/time_<variant>.csv (column time_ms) and the medians.
# Usage: scripts/vio/time_engine.sh   (run on the idle machine; numbers from the overnight runs are under load)
REPO=$(cd "$(dirname "$0")/../.." && pwd)
cd "$REPO"
export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 MKL_NUM_THREADS=2
C=configs/euroc/radius.toml
for spec in "time_grav_tilt_t5|'vote_dof=\"gravity\"' extra.max_tilt_deg=10" \
            "time_grav_tilt_t8|'vote_dof=\"gravity\"' extra.max_tilt_deg=10 take=8 query_cap=12000" \
            "time_full_t5|"; do
  v=${spec%%|*}; s=${spec#*|}
  eval "scripts/tools/mem_run.sh 10 env -u PYTHONPATH uv run python scripts/vio/run_engine.py --source okvis \
    --variant $v --cfg $C --max-queries 20 --set extra.timed=true $s" > /dev/null 2>&1
  env -u PYTHONPATH uv run python -c "import pandas as pd; d=pd.read_csv('data/work/demos/euroc/raw/$v.csv'); \
d=d[d.has_pose]; print('$v', 'median ms', round(d.time_ms.median(), 1), 'p90', round(d.time_ms.quantile(0.9), 1), 'n', len(d))"
done
