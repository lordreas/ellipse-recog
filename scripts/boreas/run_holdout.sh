#!/usr/bin/env bash
# Hold-out evaluation (sets H and HD: sessions never used for any choice) with the frozen configurations.
# Waits until every H/HD query frame is on disk, then runs five groups in parallel.
set -uo pipefail
cd "$(dirname "$0")/../.."
TAG=${1:-holdout}
export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 MKL_NUM_THREADS=2
have() { env -u PYTHONPATH uv run python - <<'PY' 2>/dev/null
import pandas as pd
from pathlib import Path
root = Path('data/boreas')
q = pd.read_csv('configs/splits/outbound/queries.csv'); q = q[q['set'].isin(['H', 'HD'])]
miss = sum(not ((root / r.sequence / 'lidar' / f'{r.lidar_stamp}.bin').exists() and (root / r.sequence / 'camera' / f'{r.camera_stamp}.png').exists()) for r in q.itertuples())
print(miss)
PY
}
until [ "$(have)" = "0" ]; do sleep 30; done
echo "frames on disk $(date +%H:%M); git $(git rev-parse --short HEAD)"
run() { local cfg=$1 name=$2; shift 2
  env -u PYTHONPATH uv run python -m ellipse_recog.eval.run --config configs/boreas/$cfg.toml --sets H HD --split all \
      --run-id "$TAG-$name" --resume --methods "$@" > "data/work/logs/run-$TAG-$name.log" 2>&1; echo "group $name exit $?"; }
run main ours ours &
run improve refit ours_refit_polish &
run improve p06 ours_refit_p06_polish &
run main refs keyframe_oracle scan_context_top50 scan_context_filtered btc std &
run main visual visual &
wait
echo "hold-out runs finished $(date +%H:%M)"
