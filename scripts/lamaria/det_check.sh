#!/bin/bash
# Repeatability of OKVIS2-X: the same sequence and configuration (mode vio) with a given binary, output folder
# data/work/demos/lamaria/okvis/<sequence>/<tag> (on the external drive, linked). Compare with same_traj.py.
# Usage: scripts/lamaria/det_check.sh <sequence> <tag> <binary>
set -e
SEQ=$1; TAG=$2; BIN=$3
REPO=$(cd "$(dirname "$0")/../.." && pwd)
MAIN=${MAIN_CHECKOUT:-/home/leonard/git/ellipse-recog}
DATA=$MAIN/data/datasets/lamaria/training/$SEQ/asl_folder/$SEQ/aria
LINK=$MAIN/data/work/demos/lamaria/okvis/$SEQ/$TAG
if [ ! -e "$LINK" ]; then
  T9=/media/leonard/T9/ellipse-recog/work/lamaria/okvis/$SEQ/$TAG
  mkdir -p "$T9" "$(dirname "$LINK")"
  ln -s "$T9" "$LINK"
fi
OUT=$(readlink -f "$LINK")
mkdir -p "$OUT/raw"
"$REPO/scripts/lamaria/py.sh" "$REPO/scripts/lamaria/okvis_config.py" "$SEQ" --mode vio --out "$OUT/okvis.yaml"
export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 MKL_NUM_THREADS=2
cd "$OUT/raw"
"$BIN" "$OUT/okvis.yaml" "$DATA" "$OUT/raw" 10 > "$OUT/raw/okvis.log" 2>&1
rm -f "$OUT/raw/full_graph_jacobian.bin" "$OUT/raw/full_graph_jacobian_noloss.bin" "$OUT/raw/causal_snapshots.bin" "$OUT/raw/final_map.g2o"
echo "$SEQ $TAG done ($BIN)"
