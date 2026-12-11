#!/bin/bash
# Diagnosis runs of OKVIS2-X on a LaMAria sequence with changed configuration values (not a result row).
# Usage: scripts/lamaria/run_okvis_variant.sh <sequence> <tag> <arguments of okvis_config.py ...>
# Output: data/work/demos/lamaria/okvis/<sequence>/<tag>/raw/ and traj_check.json.
set -e
SEQ=$1; TAG=$2; shift 2
REPO=$(cd "$(dirname "$0")/../.." && pwd)
BIN=$REPO/external/okvis2-x/build/minimal/okvis_app_export
DATA=$REPO/data/datasets/lamaria/training/$SEQ/asl_folder/$SEQ/aria
OUT=$REPO/data/work/demos/lamaria/okvis/$SEQ/$TAG
mkdir -p "$OUT/raw"
cd "$REPO"
env -u PYTHONPATH uv run python scripts/lamaria/okvis_config.py "$SEQ" --out "$OUT/okvis.yaml" "$@"
export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 MKL_NUM_THREADS=2
(cd "$OUT/raw" && /usr/bin/time -v "$BIN" "$OUT/okvis.yaml" "$DATA" "$OUT/raw" 10 > "$OUT/raw/okvis.log" 2>&1)
env -u PYTHONPATH uv run python scripts/lamaria/traj_check.py "$SEQ" --mode "$TAG" > "$OUT/traj_check.log" 2>&1
echo "$SEQ $TAG done"
