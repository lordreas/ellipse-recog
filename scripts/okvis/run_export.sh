#!/bin/bash
# Run OKVIS2-X (okvis_app_export) on one EuRoC sequence and convert the output.
# Usage: scripts/okvis/run_export.sh V1_01_easy [config]
# Raw output: data/work/demos/euroc/okvis/<SEQ>/raw/, converted files: data/work/demos/euroc/okvis/<SEQ>/.
set -e
SEQ=$1
REPO=$(cd "$(dirname "$0")/../.." && pwd)
CFG=${2:-$REPO/external/okvis2-x/config/euroc/okvis2-export.yaml}
BIN=$REPO/external/okvis2-x/build/minimal/okvis_app_export
DATA=$REPO/data/datasets/euroc/$SEQ/mav0
OUT=$REPO/data/work/demos/euroc/okvis/$SEQ
mkdir -p "$OUT/raw"
export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 MKL_NUM_THREADS=2
cd "$OUT/raw"   # the final BA writes fullBa.png into the working directory
/usr/bin/time -v "$BIN" "$CFG" "$DATA" "$OUT/raw" 10 > "$OUT/raw/okvis.log" 2>&1
cd "$REPO"
env -u PYTHONPATH uv run python scripts/okvis/convert.py "$SEQ" --config "$CFG" > "$OUT/raw/convert.log" 2>&1
if [ -f "$OUT/raw/full_graph_jacobian.bin" ]; then
  env -u PYTHONPATH uv run python scripts/okvis/marginal_cov.py "$SEQ" > "$OUT/raw/marginal_cov.log" 2>&1 || echo "$SEQ marginal covariance FAILED"
fi
echo "$SEQ done"
