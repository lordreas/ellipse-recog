#!/bin/bash
# OKVIS2-X (okvis_app_export) on one LaMAria training sequence in the pinhole ASL form.
# Usage: scripts/lamaria/run_okvis.sh <sequence> <vio|lc> [tag] [auto|zero]   (tag: output folder <mode><tag>; accelerometer bias)
# Output: data/work/demos/lamaria/okvis/<sequence>/<mode>/raw/ (the files of the export app, okvis.log).
# Start through scripts/tools/mem_run.sh and scripts/tools/gpu_lock.sh shared (processor job of several threads).
set -e
SEQ=$1
MODE=${2:-vio}
REPO=$(cd "$(dirname "$0")/../.." && pwd)
BIN=$REPO/external/okvis2-x/build/minimal/okvis_app_export
DATA=$REPO/data/datasets/lamaria/training/$SEQ/asl_folder/$SEQ/aria
TAG=${3:-}
BIAS=${4:-auto}
OUT=$REPO/data/work/demos/lamaria/okvis/$SEQ/$MODE$TAG
mkdir -p "$OUT/raw"
cd "$REPO"
env -u PYTHONPATH uv run python scripts/lamaria/okvis_config.py "$SEQ" --mode "$MODE" --acc-bias "$BIAS" --out "$OUT/okvis.yaml"
export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 MKL_NUM_THREADS=2
cd "$OUT/raw"
/usr/bin/time -v "$BIN" "$OUT/okvis.yaml" "$DATA" "$OUT/raw" 10 > "$OUT/raw/okvis.log" 2>&1
echo "$SEQ $MODE done: $(ls "$OUT/raw" | wc -l) files"
