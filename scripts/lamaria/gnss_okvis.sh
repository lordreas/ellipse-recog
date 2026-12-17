#!/bin/bash
# One OKVIS2-X run of the GNSS study (docs/lamaria_gnssokvis.md).
# Usage: scripts/lamaria/gnss_okvis.sh <sequence> <G0|G1|G2|G3> <repetition>
# Binary: external/okvis2-x/build/gnss/okvis_app_export (branch wip/lf/gnss: the export app registers the GPS reader
# callbacks and writes causal_T_GW.csv and final[_ba]_global_trajectory.csv). Configuration: colcfg_config.py (C1 +
# gps_parameters). G1/G2 read the dataset through a folder of links (cam0, cam1, imu0 of the sequence) plus
# gps0/data.csv from gnss_prep.py. Output: data/work/demos/lamaria_gnssokvis/r<rep>/<seq>/<cfg>/raw (map not kept;
# FRAME lines -> extrinsics.txt as in colcfg_okvis.sh). Start through scripts/tools/mem_run.sh.
set -e
SEQ=$1
CFG=$2
REP=$3
REPO=$(cd "$(dirname "$0")/../.." && pwd)
MAIN=${MAIN_CHECKOUT:-/home/leonard/git/ellipse-recog}
BIN=${SLAM_BIN:-$MAIN/external/okvis2-x/build/gnss/okvis_app_export}
GNS=$MAIN/data/work/demos/lamaria_gnssokvis
OUT=$GNS/r$REP/$SEQ/$CFG
DATA=$MAIN/data/datasets/lamaria/training/$SEQ/asl_folder/$SEQ/aria
if [ "$CFG" != G0 ]; then
  LINK=$GNS/data/$SEQ/$CFG
  mkdir -p "$LINK/gps0"
  for k in cam0 cam1 imu0; do ln -sfn "$DATA/$k" "$LINK/$k"; done
  GF=$CFG; [ "$CFG" = G3 ] && GF=G2      # G3: the fixes and sigma of G2 (robust initialisation off)
  cp "$GNS/gnss/$SEQ/$GF/data.csv" "$LINK/gps0/data.csv"
  DATA=$LINK
fi
mkdir -p "$OUT/raw"
rm -f "$OUT/raw/done"
"$REPO/scripts/lamaria/py.sh" "$REPO/scripts/lamaria/colcfg_config.py" "$SEQ" "$CFG" --out "$OUT/okvis.yaml"
export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 MKL_NUM_THREADS=2
export OKVIS_EXPORT_NO_SNAPSHOTS=1 OKVIS_LC_APPLIED_LOG=$OUT/raw/lc_applied.csv
echo "binary $BIN; config $CFG; repetition $REP; data $DATA" > "$OUT/raw/run_info.txt"
env | grep -E '^OKVIS_' | sort >> "$OUT/raw/run_info.txt"
cd "$OUT/raw"
/usr/bin/time -v "$BIN" "$OUT/okvis.yaml" "$DATA" "$OUT/raw" 10 > "$OUT/raw/okvis.log" 2>&1
if [ -f final_map.g2o ]; then
  grep '^FRAME ' final_map.g2o > extrinsics.txt || true
  rm -f final_map.g2o full_graph_jacobian.bin full_graph_jacobian_noloss.bin
fi
touch "$OUT/raw/done"
echo "$SEQ $CFG r$REP done: $(grep Elapsed "$OUT/raw/okvis.log" | awk '{print $NF}')"
