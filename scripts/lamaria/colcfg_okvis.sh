#!/bin/bash
# One OKVIS2-X run of the comparison with the colleague's configuration (docs/lamaria_colcfg.md).
# Usage: scripts/lamaria/colcfg_okvis.sh <sequence> <C1|C2|C3|C4> <repetition>
# Binary of the full-SLAM study (external/okvis2-x/build/inject, OKVIS commit fb02536f), stock loop closures (no
# injection), configuration from colcfg_config.py. Output: data/work/demos/lamaria_colcfg/r<rep>/<seq>/<cfg>/raw.
# The map is saved (final_map.g2o) only to read the camera extrinsics of every state (FRAME lines -> extrinsics.txt);
# the g2o file is deleted afterwards. Start through scripts/tools/mem_run.sh.
set -e
SEQ=$1
CFG=$2
REP=$3
REPO=$(cd "$(dirname "$0")/../.." && pwd)
MAIN=${MAIN_CHECKOUT:-/home/leonard/git/ellipse-recog}
BIN=${SLAM_BIN:-$MAIN/external/okvis2-x/build/inject/okvis_app_export}
OUT=$MAIN/data/work/demos/lamaria_colcfg/r$REP/$SEQ/$CFG
DATA=$MAIN/data/datasets/lamaria/training/$SEQ/asl_folder/$SEQ/aria
mkdir -p "$OUT/raw"
rm -f "$OUT/raw/done"
"$REPO/scripts/lamaria/py.sh" "$REPO/scripts/lamaria/colcfg_config.py" "$SEQ" "$CFG" --out "$OUT/okvis.yaml"
export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 MKL_NUM_THREADS=2
export OKVIS_EXPORT_NO_SNAPSHOTS=1 OKVIS_LC_APPLIED_LOG=$OUT/raw/lc_applied.csv
echo "binary $BIN; config $CFG; repetition $REP" > "$OUT/raw/run_info.txt"
env | grep -E '^OKVIS_' | sort >> "$OUT/raw/run_info.txt"
cd "$OUT/raw"
/usr/bin/time -v "$BIN" "$OUT/okvis.yaml" "$DATA" "$OUT/raw" 10 > "$OUT/raw/okvis.log" 2>&1
if [ -f final_map.g2o ]; then
  grep '^FRAME ' final_map.g2o > extrinsics.txt || true
  rm -f final_map.g2o full_graph_jacobian.bin full_graph_jacobian_noloss.bin
fi
touch "$OUT/raw/done"
echo "$SEQ $CFG r$REP done: $(grep Elapsed "$OUT/raw/okvis.log" | awk '{print $NF}')"
